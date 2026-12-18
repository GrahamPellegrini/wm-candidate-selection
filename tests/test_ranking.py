"""Known ranks, physical-episode resampling and saved-pool contracts from #48."""

import json
import pickle

import h5py
import numpy as np
import pytest
import torch
from scipy.stats import spearmanr

from wm_candidate_selection.data.indexer import WindowRef
from wm_candidate_selection.evaluation import ranking
from wm_candidate_selection.policy.shared.transforms import tf_to_policy_state


@pytest.mark.parametrize("k", [2, 3, 5, 9])
def test_positive_means_better_ranking_for_both_score_directions(k):
    errors = np.arange(k)[None, :]
    for direction, scores in (("lower", errors), ("higher", -errors)):
        rho, counts = ranking.window_correlations(scores, errors, score_direction=direction)
        assert rho[0] == pytest.approx(1)
        assert counts["undefined"] == 0
    rho, _ = ranking.window_correlations(-errors, errors)
    assert rho[0] == pytest.approx(-1)


def test_average_ties_and_undefined_windows():
    scores = [[1, 1, 3, 4, 5], [2] * 5, [1, 2, 3, 4, 5], [1, 2, 3, 4, np.nan]]
    errors = [[1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [3] * 5, [1, 2, 3, 4, 5]]
    rho, counts = ranking.window_correlations(scores, errors)
    assert rho[0] == pytest.approx(spearmanr(scores[0], errors[0]).statistic)
    assert np.isnan(rho[1:]).all()
    assert counts == dict(
        nonfinite=1, constant_score=1, constant_error=1, undefined=3, partial_score_ties=1
    )
    for bad in ([[]], [[1]], [[1, 2], [3, 4]]):
        with pytest.raises(ValueError):
            ranking.window_correlations(bad, [[1, 2]])
    with pytest.raises(ValueError, match="score_direction"):
        ranking.window_correlations([[1, 2]], [[1, 2]], score_direction="unknown")


def test_bootstrap_clusters_physical_episodes_across_fixed_seeds():
    def row(episode, rho):
        return dict(episode=episode, rho=rho)

    data = {
        "42": [row("a", 1), row("a", 1), row("b", -1), row("b", None)],
        "43": [row("a", -1), row("a", -1), row("b", 1)],
    }
    result = ranking.summarize(data, n_boot=100)
    assert result["rho"] == 0
    assert result["ci95"] == [0, 0]
    assert result["n_episodes"] == 2
    assert result["per_seed"]["42"]["rho"] == pytest.approx(1 / 3)
    assert result["per_seed"]["42"]["n_defined"] == 3
    assert ranking.summarize({"42": [row("a", None)]})["ci95"] is None
    with pytest.raises(ValueError, match="n_boot"):
        ranking.summarize(data, n_boot=0)
    with pytest.raises(ValueError, match="finite"):
        ranking.summarize({"42": [row("a", np.nan)]})


def test_native_scores_align_by_source_and_reject_bad_vectors():
    decision = dict(scores=[3, 1], candidate_decompositions=[dict(source="b"), dict(source="a")])
    assert ranking.score_map(decision) == dict(a=1, b=3)
    decision["scores"] = [3]
    with pytest.raises(ValueError):
        ranking.score_map(decision)
    decision["scores"] = dict(sources=["a", "a"], values=[1, 2])
    with pytest.raises(ValueError, match="Duplicate"):
        ranking.score_map(decision)


def test_saved_pool_loader_uses_canonical_target_and_flexible_k(tmp_path):
    frames = np.tile(np.eye(4, dtype=np.float32), (32, 1, 1))
    h5path = tmp_path / "episode.hdf5"
    with h5py.File(h5path, "w") as handle:
        handle.create_dataset("transforms/leftHand", data=frames)
    windows = [WindowRef("nested/task", "episode", 0, 32, h5path, tmp_path / "unused.mp4")]
    index = tmp_path / "windows.pkl"
    index.write_bytes(pickle.dumps(windows))
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            dict(
                windows_pkl=str(index), action_keys=["transforms/leftHand"], obs_len=16, pred_len=16
            )
        )
    )
    candidates = []
    for i in range(3):
        poses = torch.eye(4).repeat(16, 1, 1, 1)
        poses[..., :3, 3] = i
        chunk = tf_to_policy_state(poses).reshape(16, -1).tolist()
        candidates.append(dict(source=f"candidate_{i}", chunk=chunk))
    wid = "nested/task/episode/0"
    pool = dict(window_id=wid, candidates=candidates)
    decision = dict(
        window_id=wid,
        selected_source="candidate_0",
        scores=dict(sources=[c["source"] for c in candidates], values=[0, 1, 2]),
        metrics=dict(selected_immediate_translation_l2=0),
    )
    (tmp_path / "candidates.jsonl").write_text(json.dumps(pool) + "\n")
    (tmp_path / "decisions.jsonl").write_text(json.dumps(decision) + "\n")
    rows, counts, difference = ranking.load_rows(tmp_path, {}, {})
    assert rows == [dict(window_id=wid, episode="nested/task/episode", rho=1.0)]
    assert counts["undefined"] == 0
    assert difference == 0
    decision["scores"]["values"][0] = 4
    (tmp_path / "decisions.jsonl").write_text(json.dumps(decision) + "\n")
    assert ranking.load_rows(tmp_path, {}, {})[0][0]["rho"] == -0.5
    (tmp_path / "decisions.jsonl").write_text((json.dumps(decision) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate decision"):
        ranking.load_rows(tmp_path, {}, {})


def test_regeneration_requires_complete_exact_chunks(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    decision = dict(window_id="a", selected_source="source", selected_action_chunk=[[0.1]])
    for root in (old, new):
        (root / "decisions.jsonl").write_text(json.dumps(decision) + "\n")
    pool = dict(window_id="a", candidates=[dict(source="source", chunk=[[0.1]])])
    (new / "candidates.jsonl").write_text(json.dumps(pool) + "\n")
    assert ranking.verify_regenerated_pool(old, new)["accepted"]
    pool["candidates"][0]["chunk"][0][0] += 1e-12
    (new / "candidates.jsonl").write_text(json.dumps(pool) + "\n")
    assert not ranking.verify_regenerated_pool(old, new)["accepted"]
    (new / "candidates.jsonl").write_text("")
    assert not ranking.verify_regenerated_pool(old, new)["accepted"]
