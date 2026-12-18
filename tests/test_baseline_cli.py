"""Check baseline prediction origin and invariance to unseen targets."""

import pickle

import h5py
import numpy as np

from wm_candidate_selection.cli.evaluate_baselines import evaluate
from wm_candidate_selection.data.indexer import WindowRef


def test_constant_velocity_starts_at_first_unobserved_frame(tmp_path):
    path = tmp_path / "episode.hdf5"
    poses = np.tile(np.eye(4), (6, 1, 1))
    poses[:, 0, 3] = np.arange(6)
    with h5py.File(path, "w") as handle:
        handle["transforms/rightHand"] = poses
    index = tmp_path / "windows.pkl"
    index.write_bytes(pickle.dumps([WindowRef("task", "episode", 0, 6, path, tmp_path / "e.mp4")]))
    rows = evaluate(index, obs_len=3, pred_len=3, action_keys=["transforms/rightHand"])
    by_name = {r["baseline"]: r for r in rows}
    assert by_name["constant_velocity"]["translation_euclidean_m"] == 0
    assert by_name["zero_motion"]["translation_euclidean_m"] == 2
