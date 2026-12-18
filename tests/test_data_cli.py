"""Index a synthetic episode through the public handler and reload the artifact."""

import sys

import h5py
import numpy as np
import pytest

from wm_candidate_selection.cli.index_make_windows import main
from wm_candidate_selection.data.pipeline import load_windows


def test_index_preserves_window_boundaries(monkeypatch, tmp_path):
    task = tmp_path / "raw" / "task"
    task.mkdir(parents=True)
    (task / "episode.mp4").touch()
    with h5py.File(task / "episode.hdf5", "w") as handle:
        handle["transforms/rightHand"] = np.zeros((48, 4, 4))
    out = tmp_path / "index"
    monkeypatch.setattr(
        sys,
        "argv",
        ["index", "--data-dir", str(task.parent), "--output-dir", str(out), "--stride", "8"],
    )
    main()
    windows = load_windows(out / "windows_obs16_pred16_s8.pkl")
    assert [w.t0 for w in windows] == [0, 8, 16]
    assert all(w.T == 48 for w in windows)
    assert windows[0].hdf5_path == task / "episode.hdf5"


def test_index_rejects_bad_stride(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        ["index", "--data-dir", str(tmp_path), "--output-dir", str(tmp_path), "--stride", "0"],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
