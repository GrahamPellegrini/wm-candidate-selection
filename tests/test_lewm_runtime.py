from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from wm_candidate_selection.world_model.lewm import runtime


def test_training_statistics_are_separate_from_evaluation(tmp_path, monkeypatch):
    training, evaluation = tmp_path / "training", tmp_path / "evaluation"
    training.mkdir()
    evaluation.mkdir()
    with h5py.File(training / "episodes.h5", "w") as handle:
        handle["action"] = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    with h5py.File(evaluation / "episodes.h5", "w") as handle:
        handle["action"] = np.full((2, 2), 99.0, dtype=np.float32)
    (evaluation / "episode_index.jsonl").write_text("")
    monkeypatch.setattr(runtime, "_load_lewm_model", lambda _: (object(), torch.device("cpu")))
    loaded = runtime.load_lewm_runtime(
        pilot_dir=Path("unused"),
        export_dir=evaluation,
        training_export_dir=training,
    )
    try:
        np.testing.assert_array_equal(loaded.action_mean.numpy(), [[2.0, 3.0]])
        assert loaded.h5file["action"][0, 0] == 99.0
    finally:
        loaded.h5file.close()


@pytest.mark.parametrize("bad", ["shape", "finite", "std", "bounds"])
def test_action_statistics_contract(tmp_path, bad):
    arrays = dict(
        mean=np.zeros((1, 18)),
        std=np.ones((1, 18)),
        minimum=np.zeros((1, 18)),
        maximum=np.ones((1, 18)),
    )
    if bad == "shape":
        arrays["mean"] = np.zeros(18)
    elif bad == "finite":
        arrays["mean"][0, 0] = np.nan
    elif bad == "std":
        arrays["std"][0, 0] = 0
    else:
        arrays["minimum"][0, 0] = 2
    path = tmp_path / "stats.npz"
    np.savez(path, **arrays)
    with pytest.raises(ValueError):
        runtime._load_action_stats_npz(path)
