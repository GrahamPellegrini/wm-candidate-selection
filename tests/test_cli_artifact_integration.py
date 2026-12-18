"""Exercise public artifact operations and pinned historical schedule arithmetic."""

import json
from argparse import Namespace

import h5py
import numpy as np
import torch

from wm_candidate_selection.cli.generic_guard_models import _load_policy
from wm_candidate_selection.cli.runner import main
from wm_candidate_selection.convergence.exposure import plan_exposure


def test_index_to_baseline_artifacts(monkeypatch, tmp_path):
    task = tmp_path / "raw" / "task"
    task.mkdir(parents=True)
    (task / "episode.mp4").touch()
    poses = np.tile(np.eye(4), (40, 1, 1))
    poses[:, 0, 3] = np.arange(40) / 100
    with h5py.File(task / "episode.hdf5", "w") as handle:
        handle["transforms/leftHand"] = poses
        handle["transforms/rightHand"] = poses
    index = tmp_path / "index"
    main(["index", "windows", "--data-dir", str(task.parent), "--output-dir", str(index)])
    out = tmp_path / "baseline"
    main(
        [
            "evaluate",
            "baselines",
            "--windows-pkl",
            str(index / "windows_obs16_pred16_s128.pkl"),
            "--output-dir",
            str(out),
        ]
    )
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["constant_velocity"]["translation_euclidean_m"] < 1e-6
    assert metrics["zero_motion"]["translation_euclidean_m"] > 0
    assert (
        json.loads((out / "manifest.json").read_text())["candidate_selection_uses_future_frames"]
        is False
    )


def test_all_42_historical_step_counts():
    sizes = ["1k", "5k", "10k", "25k", "50k", "100k"]
    expected = {
        "act": [15, 78, 156, 390, 781, 1562],
        "diffusion": [62, 312, 625, 1562, 3125, 6250],
        "vjepa2_ac": [7, 39, 78, 195, 390, 781],
        "vjepa2_no_ac": [7, 39, 78, 195, 390, 781],
        "action_degradation": [7, 39, 78, 195, 390, 781],
        "lewm": [125, 625, 1250, 3125, 6250, 12500],
        "dexwm": [125, 625, 1250, 3125, 3125, 6250],
    }
    for model, steps in expected.items():
        plans = [plan_exposure(model_type=model, sample_size=size) for size in sizes]
        assert [p.optimizer_steps_requested for p in plans] == steps


def test_checkpoint_with_numpy_statistics_loads(monkeypatch, tmp_path):
    from wm_candidate_selection.policy.act import act

    path = tmp_path / "checkpoint.pt"
    torch.save({"normalization_stats": {"state_mean": np.zeros(18)}}, path)
    monkeypatch.setattr(act, "load_act_policy_runtime", lambda checkpoint, **k: (None, checkpoint))
    _, payload = _load_policy(Namespace(checkpoint_path=path, policy="act"), "cpu")
    assert payload["normalization_stats"]["state_mean"].shape == (18,)
