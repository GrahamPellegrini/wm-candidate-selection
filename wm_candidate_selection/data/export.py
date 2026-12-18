from __future__ import annotations

import json
import re
import shutil
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from wm_candidate_selection.data.indexer import WindowRef

_WINDOW_STEM_RE = re.compile(r"windows_obs(?P<obs>\d+)_pred(?P<pred>\d+)_s(?P<stride>\d+)$")
_ACTION_KEYS_DEFAULT = ("transforms/leftHand", "transforms/rightHand")


@dataclass(frozen=True)
class ExportedWindowSlice:
    slice_index: int
    window_id: str
    task: str
    episode_id: str
    t0: int
    t1: int
    T: int
    obs_len: int
    pred_len: int
    action_keys: tuple[str, ...]
    npz_path: str


def _window_id(window: WindowRef) -> str:
    return f"{str(window.task)}/{str(window.episode_id)}/{int(window.t0)}"


def _sort_key(window: WindowRef) -> tuple[str, str, int, int]:
    return (str(window.task), str(window.episode_id), int(window.t0), int(window.T))


def _load_windows(windows_pkl: Path) -> list[WindowRef]:
    windows_p = Path(windows_pkl)
    if not windows_p.exists():
        raise FileNotFoundError(f"windows_pkl not found: {windows_p}")
    from wm_candidate_selection.data.pipeline import load_windows

    windows = load_windows(windows_pkl)
    return sorted(windows, key=_sort_key)


def _read_window(hdf5_path: Path, key: str, t0: int, length: int) -> np.ndarray:
    import h5py

    with h5py.File(Path(hdf5_path), "r") as handle:
        if key not in handle:
            raise KeyError(f"Missing key '{key}' in {hdf5_path}")
        return np.asarray(handle[key][int(t0) : int(t0) + int(length)], dtype=np.float32)


def _tf_to_policy_state_np(tf_seq: np.ndarray) -> np.ndarray:
    arr = np.asarray(tf_seq, dtype=np.float32)
    rot = arr[..., :3, :3]
    xyz = arr[..., :3, 3]
    rot6d = np.concatenate([rot[..., :, 0], rot[..., :, 1]], axis=-1)
    return np.concatenate([rot6d, xyz], axis=-1).astype(np.float32, copy=False)


def _stack_transform_targets(tf_by_key: Sequence[np.ndarray]) -> np.ndarray:
    arrays = [np.asarray(item, dtype=np.float32) for item in tf_by_key]
    if not arrays:
        raise ValueError("Expected at least one transform sequence")
    return np.stack(arrays, axis=1).astype(np.float32, copy=False)


def _stack_policy_state_targets(tf_by_key: Sequence[np.ndarray]) -> np.ndarray:
    parts = [_tf_to_policy_state_np(item) for item in tf_by_key]
    return np.concatenate(parts, axis=-1).astype(np.float32, copy=False)


def _infer_lengths_from_windows_pkl(windows_pkl: Path) -> tuple[int | None, int | None]:
    stem = Path(windows_pkl).stem
    match = _WINDOW_STEM_RE.fullmatch(stem)
    if match is None:
        return None, None
    return int(match.group("obs")), int(match.group("pred"))


def _select_bounded_windows(
    windows: Sequence[WindowRef],
    *,
    max_windows_per_episode: int,
    max_windows: int | None,
) -> list[WindowRef]:
    if int(max_windows_per_episode) <= 0:
        raise ValueError(f"max_windows_per_episode must be > 0, got {max_windows_per_episode}")
    if max_windows is not None and int(max_windows) <= 0:
        raise ValueError(f"max_windows must be > 0 when provided, got {max_windows}")

    per_episode: dict[tuple[str, str], list[WindowRef]] = defaultdict(list)
    for window in sorted(windows, key=_sort_key):
        per_episode[(str(window.task), str(window.episode_id))].append(window)

    selected: list[WindowRef] = []
    episode_keys = sorted(per_episode.keys())
    for offset in range(int(max_windows_per_episode)):
        progressed = False
        for episode_key in episode_keys:
            episode_windows = per_episode[episode_key]
            if offset >= len(episode_windows):
                continue
            selected.append(episode_windows[offset])
            progressed = True
            if max_windows is not None and len(selected) >= int(max_windows):
                return selected
        if not progressed:
            break

    return selected


def _read_bimanual_sequences(
    window: WindowRef,
    *,
    obs_len: int,
    pred_len: int,
    action_keys: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    obs_by_key = [
        _read_window(window.hdf5_path, str(key), int(window.t0), int(obs_len))
        for key in action_keys
    ]
    action_by_key = [
        _read_window(window.hdf5_path, str(key), int(window.t0) + int(obs_len), int(pred_len))
        for key in action_keys
    ]

    obs_tf = _stack_transform_targets(obs_by_key)
    action_tf = _stack_transform_targets(action_by_key)
    obs_state = _stack_policy_state_targets(obs_by_key)
    action_state = _stack_policy_state_targets(action_by_key)
    action_state_delta = np.empty_like(action_state, dtype=np.float32)
    action_state_delta[0] = action_state[0] - obs_state[-1]
    if int(pred_len) > 1:
        action_state_delta[1:] = action_state[1:] - action_state[:-1]
    return obs_tf, action_tf, obs_state, action_state, action_state_delta


def export_window_slices(
    *,
    windows_pkl: str | Path,
    out_dir: str | Path,
    obs_len: int | None = None,
    pred_len: int | None = None,
    action_keys: Sequence[str] = _ACTION_KEYS_DEFAULT,
    max_windows_per_episode: int = 2,
    max_windows: int | None = 128,
    force: bool = False,
) -> dict[str, Any]:
    windows_p = Path(windows_pkl)
    out_p = Path(out_dir)

    inferred_obs_len, inferred_pred_len = _infer_lengths_from_windows_pkl(windows_p)
    resolved_obs_len = int(obs_len) if obs_len is not None else inferred_obs_len
    resolved_pred_len = int(pred_len) if pred_len is not None else inferred_pred_len
    if resolved_obs_len is None or resolved_pred_len is None:
        raise ValueError(
            "Could not infer obs/pred lengths from windows_pkl stem. "
            "Pass --obs_len and --pred_len explicitly."
        )
    if resolved_obs_len <= 0 or resolved_pred_len <= 0:
        raise ValueError(
            f"obs_len and pred_len must be positive, got obs_len={resolved_obs_len}, "
            f"pred_len={resolved_pred_len}"
        )

    windows = _load_windows(windows_p)
    if not windows:
        raise ValueError(f"No windows found in {windows_p}")

    selected = _select_bounded_windows(
        windows,
        max_windows_per_episode=int(max_windows_per_episode),
        max_windows=max_windows,
    )
    if not selected:
        raise ValueError("No windows selected for export")

    if out_p.exists():
        if not out_p.is_dir():
            raise ValueError(f"Output path exists but is not a directory: {out_p}")
        if force:
            shutil.rmtree(out_p)
        elif any(out_p.iterdir()):
            raise FileExistsError(f"Output directory already exists and is not empty: {out_p}")
    out_p.mkdir(parents=True, exist_ok=True)

    slices_dir = out_p / "slices"
    slices_dir.mkdir(parents=True, exist_ok=True)

    rows: list[ExportedWindowSlice] = []
    window_ids: list[str] = []
    arrays = ("obs_tf", "action_tf", "obs_state", "action_state", "action_state_delta")

    for slice_index, window in enumerate(selected):
        window_id = _window_id(window)
        t1 = int(window.t0) + int(resolved_obs_len) + int(resolved_pred_len)
        if t1 > int(window.T):
            raise ValueError(
                f"Window slice exceeds episode length for {window_id}: t1={t1} > T={int(window.T)}"
            )

        obs_tf, action_tf, obs_state, action_state, action_state_delta = _read_bimanual_sequences(
            window,
            obs_len=resolved_obs_len,
            pred_len=resolved_pred_len,
            action_keys=action_keys,
        )

        slice_path = slices_dir / f"slice_{slice_index:06d}.npz"
        tmp_path = slice_path.with_suffix(".npz.tmp")
        with tmp_path.open("wb") as handle:
            np.savez_compressed(
                handle,
                obs_tf=obs_tf,
                action_tf=action_tf,
                obs_state=obs_state,
                action_state=action_state,
                action_state_delta=action_state_delta,
            )
        tmp_path.replace(slice_path)

        rows.append(
            ExportedWindowSlice(
                slice_index=int(slice_index),
                window_id=window_id,
                task=str(window.task),
                episode_id=str(window.episode_id),
                t0=int(window.t0),
                t1=int(t1),
                T=int(window.T),
                obs_len=int(resolved_obs_len),
                pred_len=int(resolved_pred_len),
                action_keys=tuple(str(key) for key in action_keys),
                npz_path=str(Path("slices") / slice_path.name),
            )
        )
        window_ids.append(window_id)

    window_ids_path = out_p / "window_ids.txt"
    window_ids_path.write_text("\n".join(window_ids) + "\n", encoding="utf-8")

    records_path = out_p / "slices.jsonl"
    with records_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(asdict(row)) + "\n")

    manifest = {
        "schema_version": "wm_candidate_selection.egodex.export_window_slices.v1",
        "windows_pkl": str(windows_p),
        "out_dir": str(out_p),
        "obs_len": int(resolved_obs_len),
        "pred_len": int(resolved_pred_len),
        "action_keys": [str(key) for key in action_keys],
        "max_windows_per_episode": int(max_windows_per_episode),
        "max_windows": int(max_windows) if max_windows is not None else None,
        "num_source_windows": int(len(windows)),
        "num_exported_windows": int(len(rows)),
        "arrays": list(arrays),
        "window_ids_path": "window_ids.txt",
        "records_path": "slices.jsonl",
        "slice_dir": "slices",
    }
    manifest_path = out_p / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "manifest_path": manifest_path,
        "window_ids_path": window_ids_path,
        "records_path": records_path,
        "num_exported_windows": len(rows),
        "num_source_windows": len(windows),
        "selected_windows": rows,
    }
