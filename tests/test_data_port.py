"""CPU contracts with tiny synthetic episodes and known wrist poses."""

import pickle
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from wm_candidate_selection.data.export import (
    _stack_policy_state_targets,
    _tf_to_policy_state_np,
)
from wm_candidate_selection.data.hdf5_io import compute_episode_lengths, read_window
from wm_candidate_selection.data.indexer import build_window_index, discover_episodes
from wm_candidate_selection.data.pipeline import load_windows
from wm_candidate_selection.data.video import extract_frames_opencv, get_frame_indices
from wm_candidate_selection.data.wm_extraction import (
    _ALL_KEYS,
    _read_poses,
    _sample_dexwm_frame_indices,
    _window_selection,
)
from wm_candidate_selection.utils.paths import BenchmarkPaths
from wm_candidate_selection.utils.runtime_paths import normalize_path_for_runtime
from wm_candidate_selection.utils.timing import StageTimer, aggregate_window_timings


@pytest.fixture
def episode(tmp_path):
    task = tmp_path / "pick"
    task.mkdir()
    (task / "1.mp4").touch()
    (task / "orphan.mp4").touch()
    transforms = np.tile(np.eye(4), (9, 1, 1))
    transforms[:, 0, 3] = np.arange(9)
    with h5py.File(task / "1.hdf5", "w") as f:
        f["transforms/rightHand"] = transforms
    episodes, missing = discover_episodes(tmp_path)
    assert missing == 1
    return episodes


def test_windows_include_last_complete_window_and_skip_short_episode(episode):
    lengths = compute_episode_lengths(episode)
    windows = build_window_index(episode, lengths, obs_len=2, pred_len=3, stride=2)
    assert [w.t0 for w in windows] == [0, 2, 4]
    assert build_window_index(episode, lengths, 5, 5, 1) == []
    np.testing.assert_array_equal(
        read_window(windows[-1].hdf5_path, "transforms/rightHand", 4, 5)[:, 0, 3], np.arange(4, 9)
    )


@pytest.mark.parametrize("obs,pred,stride", [(0, 3, 1), (2, -1, 1), (2, 3, 0)])
def test_window_parameters_must_be_positive(episode, obs, pred, stride):
    with pytest.raises(ValueError):
        build_window_index(episode, compute_episode_lengths(episode), obs, pred, stride)


def test_pickle_roundtrip(episode, tmp_path):
    windows = build_window_index(episode, compute_episode_lengths(episode), 2, 3, 2)
    path = tmp_path / "windows.pkl"
    path.write_bytes(pickle.dumps(windows))
    assert load_windows(path) == windows


def test_wrist_rotation_columns_translation_and_bimanual_order():
    left = np.eye(4)[None]
    left[0, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    left[0, :3, 3] = [1, 2, 3]
    right = np.eye(4)[None]
    right[0, :3, 3] = [-1, -2, -3]
    np.testing.assert_allclose(_tf_to_policy_state_np(left), [[0, 1, 0, -1, 0, 0, 1, 2, 3]])
    state = _stack_policy_state_targets([left, right])
    assert state.shape == (1, 18)
    np.testing.assert_allclose(state[0, 9:], [1, 0, 0, 0, 1, 0, -1, -2, -3])
    assert state.dtype == np.float32


def test_camera_reference_transform(tmp_path):
    path = tmp_path / "poses.h5"
    pose = np.eye(4)[None]
    pose[0, :3, 3] = [2, 3, 4]
    camera = np.eye(4)[None]
    camera[0, :3, 3] = [1, 1, 1]
    with h5py.File(path, "w") as f:
        for key in _ALL_KEYS:
            f["transforms/" + key] = pose
        f["transforms/camera"] = camera
    with h5py.File(path) as f:
        poses = _read_poses(f, 0, np.linalg.inv(camera[0]))
    np.testing.assert_allclose(poses[:42], np.tile([1, 2, 3], (42, 1)))
    np.testing.assert_allclose(poses[-2:], [[1, 1, 1], [0, 0, 0]])


@pytest.mark.parametrize(
    "sampling,expected", [("even", [10, 15]), ("last_obs", [12, 13]), ("mixed", [10, 14])]
)
def test_frame_sampling(sampling, expected):
    assert get_frame_indices(10, 4, 2, 2, sampling) == expected


def test_empty_video_request():
    assert extract_frames_opencv(Path("unused.mp4"), [], (6, 4)).shape == (0, 4, 6, 3)


@pytest.mark.parametrize("frames", [1, 5, 121, 500])
def test_dexwm_sampling_is_repeatable_and_bounded(frames):
    kwargs = dict(total_frames=frames, frame_seg=0.5, num_context=8, max_context_len=120, seed=3)
    indices = _sample_dexwm_frame_indices(**kwargs)
    np.testing.assert_array_equal(indices, _sample_dexwm_frame_indices(**kwargs))
    assert len(indices) == 9
    assert np.all(np.diff(indices) >= 0)
    assert indices.min() >= 0 and indices.max() < frames


def test_selection_hash_survives_root_relocation(tmp_path):
    roots = [tmp_path / "a" / "part1", tmp_path / "b" / "part1"]
    for root in roots:
        root.mkdir(parents=True)
        (root / "clip.mp4").write_bytes(b"fixture")
    kwargs = dict(limit_windows=3, selection_seed=42, temporal_seed=0)
    a, count, digest, parts = _window_selection([roots[0]], **kwargs)
    b, _, relocated_digest, _ = _window_selection([roots[1]], **kwargs)
    assert digest == relocated_digest and count == 10 and parts == {"part1": 3}
    assert [x["window_id"] for x in a] == [x["window_id"] for x in b]


def test_paths_are_config_relative_with_environment_override(tmp_path, monkeypatch):
    cfg = tmp_path / "benchmark.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "paths": dict(
                    project_root=".", datasets_root="data", runs_root="runs", cache_root="cache"
                )
            }
        )
    )
    roots = BenchmarkPaths.from_config(cfg)
    assert roots.egodex_raw == tmp_path / "data/egodex/raw"
    monkeypatch.setenv("OUTPUT_ROOT", str(tmp_path / "output"))
    assert BenchmarkPaths.from_config(cfg).runs_root == tmp_path / "output"
    assert normalize_path_for_runtime(tmp_path / "missing") == tmp_path / "missing"


def test_cpu_timing():
    assert StageTimer("fixture").summary()["fixture_elapsed_seconds"] >= 0
    assert aggregate_window_timings([{"total_ms": 1}, {"total_ms": 3}])["total_ms_mean"] == 2


def test_hdf5_conversion_preserves_frame_and_id_alignment(tmp_path):
    import json

    from wm_candidate_selection.data.hdf5_io import convert_hdf5_extraction_to_numpy

    values = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    with h5py.File(tmp_path / "vjepa2_embeddings.h5", "w") as f:
        f["embeddings"] = values
        f["window_ids"] = [7, 9]
    (tmp_path / "manifest.json").write_text("{}")
    out = tmp_path / "converted"
    convert_hdf5_extraction_to_numpy(tmp_path, out)
    np.testing.assert_array_equal(np.load(out / "embeddings.npy"), values.reshape(6, 4))
    assert (out / "window_ids.txt").read_text().splitlines() == ["7"] * 3 + ["9"] * 3
    assert json.loads((out / "manifest.json").read_text())["num_frames_total"] == 6


def test_legacy_extractor_rejects_placeholder_output(tmp_path):
    from wm_candidate_selection.data.extractor import DataExtractor

    extractor = DataExtractor("dexwm_keypoints", tmp_path)
    with pytest.raises(NotImplementedError):
        extractor.extract("train_part1", tmp_path / "unused.pkl")
    assert not list(tmp_path.rglob("*.h5"))


def test_video_decode_preserves_order_duplicates_rgb_and_rectangle(tmp_path):
    import cv2

    path = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (16, 12))
    assert writer.isOpened()
    for value in (20, 100, 200):
        frame = np.zeros((12, 16, 3), dtype=np.uint8)
        frame[..., 2] = value
        writer.write(frame)
    writer.release()
    frames = extract_frames_opencv(path, [2, 0, 2], (8, 6))
    assert frames.shape == (3, 6, 8, 3)
    np.testing.assert_array_equal(frames[0], frames[2])
    assert frames[0, ..., 0].mean() > 190 and frames[1, ..., 0].mean() < 30
    assert frames[..., 2].mean() < 5
