"""Bounded EgoDex episode export for LeWM."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from wm_candidate_selection.data.video import extract_frame_range_opencv
from wm_candidate_selection.policy.shared.transforms import stack_policy_state_targets


def _parse_csv(raw: str) -> tuple[str, ...]:
    return tuple((part.strip() for part in str(raw).split(",") if part.strip()))


def _task_filter(raw: str | None) -> set[str]:
    if raw is None:
        return set()
    return {part.strip() for part in str(raw).split(",") if part.strip()}


def _episode_filter(raw: str | None) -> set[str]:
    if raw is None:
        return set()
    return {part.strip() for part in str(raw).split(",") if part.strip()}


def _selection_pairs(
    selection_file: Path | None, *, top_episodes: int, require_non_act: bool
) -> list[tuple[str, str]]:
    if selection_file is None:
        return []
    path = Path(selection_file)
    if not path.exists():
        raise FileNotFoundError(f"Selection file not found: {path}")
    counts: Counter[tuple[str, str]] = Counter()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            meta = payload.get("meta") or {}
            task = str(meta.get("task", "")).strip()
            episode_id = str(meta.get("episode_id", "")).strip()
            if not task or not episode_id:
                continue
            if require_non_act and str(payload.get("selected_source", "act")) == "act":
                continue
            counts[task, episode_id] += 1
    pairs = list(counts.keys())
    if int(top_episodes) > 0:
        pairs = [pair for pair, _ in counts.most_common(int(top_episodes))]
    return pairs


def _read_state_sequence(
    hdf5_path: str, *, action_keys: tuple[str, ...], length: int
) -> np.ndarray:
    with h5py.File(Path(hdf5_path), "r") as handle:
        tf_by_key = [
            np.asarray(handle[str(key)][: int(length)], dtype=np.float32) for key in action_keys
        ]
    return stack_policy_state_targets(tf_by_key).astype(np.float32, copy=False)


def _compression_kwargs(kind: str) -> dict[str, Any]:
    normalized = str(kind).strip().lower()
    if normalized in {"", "none", "off", "false"}:
        return {}
    if normalized not in {"lzf", "gzip"}:
        raise ValueError(f"Unsupported compression kind: {kind}")
    return {"compression": normalized}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_eta(done: int, total: int, elapsed_s: float) -> float | None:
    if done <= 0 or total <= done or elapsed_s <= 0:
        return None
    rate = float(done) / float(elapsed_s)
    if rate <= 1e-09:
        return None
    return float(total - done) / rate


def _fmt_eta(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60.0:.1f}m"
    if seconds < 86400:
        return f"{seconds / 3600.0:.1f}h"
    return f"{seconds / 86400.0:.2f}d"


def _dataset_chunk_len(total_rows: int, *, upper: int) -> int:
    return max(1, min(int(total_rows), int(upper)))


def _build_shard_plan(
    selected: list[dict[str, Any]], *, num_shards: int
) -> list[list[dict[str, Any]]]:
    shard_count = max(1, min(int(num_shards), len(selected)))
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(shard_count)]
    rows_per_bucket = [0 for _ in range(shard_count)]
    for row in sorted(selected, key=lambda item: int(item["kept_frames"]), reverse=True):
        target_idx = min(range(shard_count), key=lambda idx: rows_per_bucket[idx])
        buckets[target_idx].append(row)
        rows_per_bucket[target_idx] += int(row["kept_frames"])
    return buckets


def _write_shard(
    *,
    shard_idx: int,
    shard_dir: Path,
    episodes: list[dict[str, Any]],
    action_keys: tuple[str, ...],
    state_dim_per_key: int,
    image_size: int,
    compression: str,
    progress_every_episodes: int,
    progress_every_rows: int,
) -> dict[str, Any]:
    shard_dir.mkdir(parents=True, exist_ok=True)
    total_rows = int(sum((int(ep["kept_frames"]) for ep in episodes)))
    action_dim = len(action_keys) * state_dim_per_key
    h5_path = shard_dir / "episodes.h5"
    index_path = shard_dir / "episode_index.jsonl"
    manifest_path = shard_dir / "manifest.json"
    progress_path = shard_dir / "progress.json"
    compression_kwargs = _compression_kwargs(compression)
    start = time.time()
    rows_written = 0
    episodes_done = 0
    chunk_pixels = (_dataset_chunk_len(total_rows, upper=128), int(image_size), int(image_size), 3)
    chunk_state = (_dataset_chunk_len(total_rows, upper=2048), int(action_dim))
    _write_json(
        progress_path,
        {
            "status": "running",
            "phase": "write_shard",
            "shard_idx": int(shard_idx),
            "episodes_done": 0,
            "episodes_total": int(len(episodes)),
            "rows_written": 0,
            "rows_total": int(total_rows),
            "elapsed_s": 0.0,
        },
    )
    with (
        h5py.File(h5_path, "w", libver="latest") as handle,
        index_path.open("w", encoding="utf-8") as index_handle,
    ):
        pixels_ds = handle.create_dataset(
            "pixels",
            shape=(int(total_rows), int(image_size), int(image_size), 3),
            dtype=np.uint8,
            chunks=chunk_pixels,
            **compression_kwargs,
        )
        state_ds = handle.create_dataset(
            "state",
            shape=(int(total_rows), int(action_dim)),
            dtype=np.float32,
            chunks=chunk_state,
            **compression_kwargs,
        )
        action_ds = handle.create_dataset(
            "action",
            shape=(int(total_rows), int(action_dim)),
            dtype=np.float32,
            chunks=chunk_state,
            **compression_kwargs,
        )
        episode_idx_ds = handle.create_dataset(
            "episode_idx",
            shape=(int(total_rows),),
            dtype=np.int32,
            chunks=(_dataset_chunk_len(total_rows, upper=4096),),
            **compression_kwargs,
        )
        step_idx_ds = handle.create_dataset(
            "step_idx",
            shape=(int(total_rows),),
            dtype=np.int32,
            chunks=(_dataset_chunk_len(total_rows, upper=4096),),
            **compression_kwargs,
        )
        ep_len_ds = handle.create_dataset("ep_len", shape=(len(episodes),), dtype=np.int32)
        ep_offset_ds = handle.create_dataset("ep_offset", shape=(len(episodes),), dtype=np.int64)
        cursor = 0
        for ep_idx, episode in enumerate(episodes):
            kept = int(episode["kept_frames"])
            pixels = extract_frame_range_opencv(
                Path(episode["mp4_path"]),
                start_idx=0,
                end_exclusive=kept,
                target_shape=(int(image_size), int(image_size)),
            )
            states = _read_state_sequence(
                str(episode["hdf5_path"]), action_keys=action_keys, length=kept
            )
            if int(states.shape[0]) != kept:
                raise ValueError(
                    f"State sequence mismatch for {episode['hdf5_path']}: {states.shape}"
                )
            actions = np.zeros_like(states, dtype=np.float32)
            if kept > 1:
                actions[:-1] = (states[1:] - states[:-1]).astype(np.float32, copy=False)
            pixels_ds[cursor : cursor + kept] = pixels
            state_ds[cursor : cursor + kept] = states
            action_ds[cursor : cursor + kept] = actions
            episode_idx_ds[cursor : cursor + kept] = int(ep_idx)
            step_idx_ds[cursor : cursor + kept] = np.arange(int(kept), dtype=np.int32)
            ep_len_ds[ep_idx] = int(kept)
            ep_offset_ds[ep_idx] = int(cursor)
            index_handle.write(
                json.dumps(
                    {
                        "episode_index": int(ep_idx),
                        "task": str(episode["task"]),
                        "episode_id": str(episode["episode_id"]),
                        "hdf5_path": str(episode["hdf5_path"]),
                        "mp4_path": str(episode["mp4_path"]),
                        "kept_frames": int(kept),
                        "source_frames": int(episode["source_frames"]),
                        "source_frame_start": 0,
                        "source_frame_end_exclusive": int(kept),
                        "offset": int(cursor),
                        "shard_idx": int(shard_idx),
                    }
                )
                + "\n"
            )
            cursor += int(kept)
            episodes_done += 1
            rows_written += int(kept)
            if (
                episodes_done == len(episodes)
                or (
                    int(progress_every_episodes) > 0
                    and episodes_done % int(progress_every_episodes) == 0
                )
                or (int(progress_every_rows) > 0 and rows_written % int(progress_every_rows) < kept)
            ):
                elapsed_s = time.time() - start
                _write_json(
                    progress_path,
                    {
                        "status": "running",
                        "phase": "write_shard",
                        "shard_idx": int(shard_idx),
                        "episodes_done": int(episodes_done),
                        "episodes_total": int(len(episodes)),
                        "rows_written": int(rows_written),
                        "rows_total": int(total_rows),
                        "elapsed_s": float(elapsed_s),
                    },
                )
    elapsed_s = time.time() - start
    manifest = {
        "schema_version": "wm_candidate_selection.lewm_export_shard_manifest.v1",
        "shard_idx": int(shard_idx),
        "num_episodes": int(len(episodes)),
        "num_rows": int(total_rows),
        "image_size": int(image_size),
        "state_dim_per_key": int(state_dim_per_key),
        "action_dim": int(action_dim),
        "compression": str(compression).lower(),
        "episodes_h5": str(h5_path),
        "episode_index_jsonl": str(index_path),
        "elapsed_s": float(elapsed_s),
    }
    _write_json(manifest_path, manifest)
    _write_json(
        progress_path,
        {
            "status": "completed",
            "phase": "write_shard",
            "shard_idx": int(shard_idx),
            "episodes_done": int(len(episodes)),
            "episodes_total": int(len(episodes)),
            "rows_written": int(total_rows),
            "rows_total": int(total_rows),
            "elapsed_s": float(elapsed_s),
        },
    )
    return manifest
