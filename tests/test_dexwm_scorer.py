import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wm_candidate_selection.world_model.dexwm.scorer import (
    DexWMNativeScorer,
    dexwm_flat_actions_from_policy_chunk,
    load_support_bank,
    nearest_support_latents,
)
from wm_candidate_selection.world_model.dexwm.upstream_runtime import UpstreamDexWMRuntime


def test_training_bank_cap_and_global_retrieval(tmp_path):
    ids = [f"task_a/ep/{i}" for i in range(5)] + [f"task_b/ep/{i}" for i in range(3)]
    np.save(tmp_path / "emb.npy", np.arange(16, dtype=np.float32).reshape(8, 2))
    (tmp_path / "ids.jsonl").write_text(
        "\n".join(json.dumps({"window_id": wid, "row": i}) for i, wid in enumerate(ids))
    )
    windows = dict.fromkeys(ids)
    a = load_support_bank(tmp_path, windows, per_task_limit=2, seed=42)
    b = load_support_bank(tmp_path, windows, per_task_limit=2, seed=42)
    assert a["ids"] == b["ids"]
    assert a["per_task_counts"] == {"task_a": 2, "task_b": 2}
    bank = {"emb": np.array([[0.0, 0.0], [1.0, 1.0]]), "task_rows": {"a": [0]}}
    np.testing.assert_array_equal(
        nearest_support_latents(np.ones(2), bank, task="a", topk=1), [[1.0, 1.0]]
    )
    np.testing.assert_array_equal(
        nearest_support_latents(np.ones(2), bank, task="a", topk=1, task_scoped=True), [[0.0, 0.0]]
    )


def test_wrist_sampling_matches_source():
    chunk = np.arange(16 * 18).reshape(16, 18)
    np.testing.assert_array_equal(
        dexwm_flat_actions_from_policy_chunk(chunk), chunk[[0, 2, 4, 6, 9, 11, 13, 15]]
    )
    with pytest.raises(ValueError, match="T,18"):
        dexwm_flat_actions_from_policy_chunk(np.zeros((16, 7)))


class FakeModel:
    def forward_from_emb(self, tokens, actions, rel_t, *, action_diff):
        assert action_diff
        assert rel_t.shape == (len(actions), 8)
        pred = tokens.clone()
        pred[:, -1] += actions.mean(dim=(1, 2)).view(-1, 1, 1)
        return pred, None, None, None, None


@pytest.fixture
def scorer_args(tmp_path):
    np.save(tmp_path / "emb.npy", np.zeros((1, 3), dtype=np.float32))
    (tmp_path / "ids.jsonl").write_text('{"window_id":"task/train/0","row":0}\n')
    runtime = object.__new__(UpstreamDexWMRuntime)
    runtime.device = torch.device("cpu")
    runtime.info = SimpleNamespace(data_num_context=8)
    runtime.model = FakeModel()
    return dict(
        runtime=runtime,
        bank_emb_dir=tmp_path,
        support_windows={"task/train/0": SimpleNamespace(hdf5_path="train.h5")},
        evaluation_windows=[SimpleNamespace(hdf5_path="test.h5")],
        support_split_role="training_only",
    )


@pytest.mark.parametrize("k", [2, 3, 7])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_argmax_and_b3_source_indices(scorer_args, k, batch_size):
    scorer = DexWMNativeScorer(**scorer_args, candidate_batch_size=batch_size)
    kwargs = dict(
        observation_patch_tokens=np.zeros((1, 1, 2, 3)),
        candidates=[np.full((16, 18), i) for i in range(k)],
        rel_t=np.ones(8, dtype=np.int32),
        task="task",
    )
    b2 = scorer.score_candidates(**kwargs, branch="b2")
    b3 = scorer.score_candidates(**kwargs, branch="b3")
    assert b2["selected_index"] == 0
    assert b3["selected_index"] == 1
    assert b2["scores"].dtype == np.float32
    np.testing.assert_allclose(b2["scores"], -np.arange(k) * np.sqrt(3), atol=1e-6)
    np.testing.assert_array_equal(b3["eligible_indices"], np.arange(1, k))
    assert scorer.information_access().is_causal
    assert scorer.wm_family() == "dexwm"
    with pytest.raises(ValueError, match="observation-only"):
        scorer.score_candidates(**(kwargs | {"observation_patch_tokens": np.zeros((1, 9, 2, 3))}))


def test_support_evaluation_separation(scorer_args):
    with pytest.raises(ValueError, match="training-only"):
        DexWMNativeScorer(**(scorer_args | {"support_split_role": "evaluation_transductive"}))
    with pytest.raises(ValueError, match="overlap"):
        DexWMNativeScorer(
            **(scorer_args | {"evaluation_windows": list(scorer_args["support_windows"].values())})
        )
