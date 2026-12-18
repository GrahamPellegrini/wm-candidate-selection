import sys

import h5py
import numpy as np
import pytest

from wm_candidate_selection.cli import build_training_action_stats
from wm_candidate_selection.world_model.training_action_prior import (
    _action_prior,
    _load_action_stats,
    policy_state_chunks_to_action_deltas,
)


def test_fixed_zscore_and_bound_penalty():
    chunks = [np.array([[1.0, 2.0], [2.0, 4.0]]), np.zeros((2, 2))]
    kwargs = dict(
        current_state=np.zeros(2),
        action_mean=np.zeros(2),
        action_std=np.array([1, 2]),
        action_min=np.zeros(2),
        action_max=np.array([0.5, 1]),
    )
    penalty, bounds = _action_prior(chunks, **kwargs)
    np.testing.assert_array_equal(penalty, [1, 0])
    np.testing.assert_array_equal(bounds, [0.25, 0])
    assert np.argmax(-penalty) == 1
    kwargs["action_max"] = np.full(2, 100)
    changed, new_bounds = _action_prior(chunks, **kwargs)
    np.testing.assert_array_equal(changed, penalty)
    np.testing.assert_array_equal(new_bounds, 0)


def test_delta_contract():
    np.testing.assert_array_equal(
        policy_state_chunks_to_action_deltas(
            [np.array([[2.0, 4.0], [5.0, 6.0]])], current_state=np.array([1.0, 1.0])
        ),
        [[[1, 3], [3, 2]]],
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        policy_state_chunks_to_action_deltas([np.zeros((2, 3))], current_state=np.zeros(2))
    with pytest.raises(ValueError, match="non-finite"):
        policy_state_chunks_to_action_deltas([np.full((2, 2), np.nan)], current_state=np.zeros(2))


def test_statistics_builder_matches_training_export(tmp_path, monkeypatch):
    task = tmp_path / "training" / "task"
    task.mkdir(parents=True)
    (task / "1.mp4").touch()
    tf = np.repeat(np.eye(4, dtype=np.float32)[None], 3, axis=0)
    tf[:, 0, 3] = [0, 1, 3]
    with h5py.File(task / "1.hdf5", "w") as handle:
        for side in ("leftHand", "rightHand"):
            handle.create_dataset("transforms/" + side, data=tf)
    out = tmp_path / "stats"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stats",
            "--data-dir",
            str(task.parent),
            "--output-dir",
            str(out),
            "--expected-episodes",
            "1",
            "--expected-rows",
            "3",
        ],
    )
    build_training_action_stats.main()
    mean, std, low, high = _load_action_stats(out / "action_stats.npz")
    assert mean.shape == std.shape == low.shape == high.shape == (18,)
    # Each export appends one zero delta after the two observed translations.
    np.testing.assert_allclose(mean[[6, 15]], [1, 1])
    np.testing.assert_allclose(std[[6, 15]], np.sqrt(2 / 3), rtol=1e-6)
    assert np.all(std > 0)
