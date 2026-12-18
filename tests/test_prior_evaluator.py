import json
import pickle
import sys

import h5py
import numpy as np
import pytest

from wm_candidate_selection.cli import evaluate_training_action_prior as evaluator
from wm_candidate_selection.data.indexer import WindowRef
from wm_candidate_selection.policy.shared.transforms import stack_policy_state_targets


@pytest.mark.parametrize("branch", ["b2", "b3"])
@pytest.mark.parametrize("future_x", [0, 100])
def test_frozen_prior_evaluator(tmp_path, monkeypatch, branch, future_x):
    hdf5 = tmp_path / "episode.hdf5"
    tf = np.repeat(np.eye(4, dtype=np.float32)[None], 4, axis=0)
    tf[2:, 0, 3] = future_x
    with h5py.File(hdf5, "w") as handle:
        for side in ("leftHand", "rightHand"):
            handle.create_dataset("transforms/" + side, data=tf)
    state = stack_policy_state_targets([tf[:2], tf[:2]])
    moving = state.copy()
    moving[:, [6, 15]] = [[1, 1], [2, 2]]
    candidates = tmp_path / "candidates.jsonl"
    candidates.write_text(
        json.dumps(
            {
                "window_id": "task/1/0",
                "candidates": [
                    {"source": "diffusion_transformer_0", "chunk": moving.tolist()},
                    {"source": "diffusion_transformer_1", "chunk": state.tolist()},
                ],
            }
        )
        + "\n"
    )
    windows = tmp_path / "windows.pkl"
    windows.write_bytes(pickle.dumps([WindowRef("task", "1", 0, 4, hdf5, tmp_path / "1.mp4")]))
    stats = tmp_path / "stats.npz"
    np.savez(stats, mean=np.zeros(18), std=np.ones(18), minimum=np.zeros(18), maximum=np.zeros(18))
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prior",
            "--candidates-jsonl",
            str(candidates),
            "--windows-pkl",
            str(windows),
            "--action-stats",
            str(stats),
            "--output-root",
            str(output),
            "--branch",
            branch,
            "--obs-len",
            "2",
            "--pred-len",
            "2",
            "--timestamp",
            "20000101",
        ],
    )
    evaluator.main()
    run = output / "test" / "diffusion_transformer_training_action_prior" / "20000101"
    manifest = json.loads((run / "manifest.json").read_text())
    decision = json.loads((run / "decisions.jsonl").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    assert manifest["wm_family"] == "training_action_prior"
    assert manifest["k"] == 2 and manifest["eligible_candidate_indices"] == [0, 1]
    assert manifest["support_split_role"] == "no_support_bank"
    assert manifest["candidate_selection_uses_future_frames"] is False
    assert manifest["candidate_selection_uses_target_actions"] is False
    assert decision["selected_candidate_index"] == np.argmax(decision["scores"]["values"]) == 1
    np.testing.assert_allclose(decision["scores"]["values"], [-1 / 9, 0])
    assert metrics["act_selected_rate"] == 0
    assert (run / "candidates.jsonl").read_bytes() == candidates.read_bytes()
