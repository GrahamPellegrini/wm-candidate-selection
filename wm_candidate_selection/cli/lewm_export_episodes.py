"""Bounded EgoDex episode export for LeWM."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from wm_candidate_selection.cli.common import ArgumentParser
from wm_candidate_selection.cli.lewm_export_helpers import (
    _build_shard_plan,
    _episode_filter,
    _fmt_eta,
    _parse_csv,
    _read_json,
    _safe_eta,
    _selection_pairs,
    _task_filter,
    _write_json,
    _write_shard,
)
from wm_candidate_selection.data.hdf5_io import compute_episode_lengths
from wm_candidate_selection.data.indexer import discover_episodes
from wm_candidate_selection.policy.shared.constants import DEFAULT_ACTION_KEYS
from wm_candidate_selection.utils.paths import BenchmarkPaths


def _assemble_virtual_export(
    *,
    out_dir: Path,
    shard_dirs: list[Path],
    split_name: str,
    data_dir: Path,
    task_filter: set[str],
    episode_filter: set[str],
    selection_file: Path | None,
    selection_top_episodes: int,
    selection_require_non_act: bool,
    selected_pairs: list[tuple[str, str]],
    action_keys: tuple[str, ...],
    state_dim_per_key: int,
    max_episodes: int,
    max_rows: int,
    max_frames_per_episode: int,
    image_size: int,
    missing_pairs_ignored: int,
    progress_path: Path,
    start_time: float,
    compression: str,
) -> Path:
    manifests = [_read_json(shard_dir / "manifest.json") for shard_dir in shard_dirs]
    total_rows = int(sum((int(m["num_rows"]) for m in manifests)))
    action_dim = (
        int(manifests[0]["action_dim"]) if manifests else len(action_keys) * state_dim_per_key
    )
    merged_index_path = out_dir / "episode_index.jsonl"
    merged_h5_path = out_dir / "episodes.h5"
    merged_manifest_path = out_dir / "manifest.json"
    pixel_layout = h5py.VirtualLayout(
        shape=(int(total_rows), int(image_size), int(image_size), 3), dtype=np.uint8
    )
    state_layout = h5py.VirtualLayout(shape=(int(total_rows), int(action_dim)), dtype=np.float32)
    action_layout = h5py.VirtualLayout(shape=(int(total_rows), int(action_dim)), dtype=np.float32)
    episode_idx_layout = h5py.VirtualLayout(shape=(int(total_rows),), dtype=np.int32)
    step_idx_layout = h5py.VirtualLayout(shape=(int(total_rows),), dtype=np.int32)
    ep_lens: list[int] = []
    ep_offsets: list[int] = []
    global_row_cursor = 0
    global_episode_cursor = 0
    with merged_index_path.open("w", encoding="utf-8") as merged_index:
        for shard_manifest, shard_dir in zip(manifests, shard_dirs):
            shard_h5_rel = str((shard_dir / "episodes.h5").relative_to(out_dir))
            shard_rows = int(shard_manifest["num_rows"])
            if shard_rows <= 0:
                continue
            pixel_layout[global_row_cursor : global_row_cursor + shard_rows] = h5py.VirtualSource(
                str(shard_h5_rel),
                "pixels",
                shape=(int(shard_rows), int(image_size), int(image_size), 3),
            )
            state_layout[global_row_cursor : global_row_cursor + shard_rows] = h5py.VirtualSource(
                str(shard_h5_rel), "state", shape=(int(shard_rows), int(action_dim))
            )
            action_layout[global_row_cursor : global_row_cursor + shard_rows] = h5py.VirtualSource(
                str(shard_h5_rel), "action", shape=(int(shard_rows), int(action_dim))
            )
            episode_idx_layout[global_row_cursor : global_row_cursor + shard_rows] = (
                h5py.VirtualSource(str(shard_h5_rel), "episode_idx", shape=(int(shard_rows),))
            )
            step_idx_layout[global_row_cursor : global_row_cursor + shard_rows] = (
                h5py.VirtualSource(str(shard_h5_rel), "step_idx", shape=(int(shard_rows),))
            )
            with (shard_dir / "episode_index.jsonl").open("r", encoding="utf-8") as handle:
                for line in handle:
                    payload = json.loads(line)
                    kept_frames = int(payload["kept_frames"])
                    local_offset = int(payload["offset"])
                    rewritten = dict(payload)
                    rewritten["episode_index"] = int(global_episode_cursor)
                    rewritten["offset"] = int(global_row_cursor + local_offset)
                    rewritten["shard_relpath"] = str(shard_h5_rel)
                    merged_index.write(json.dumps(rewritten) + "\n")
                    ep_lens.append(kept_frames)
                    ep_offsets.append(int(global_row_cursor + local_offset))
                    global_episode_cursor += 1
            global_row_cursor += shard_rows
    with h5py.File(merged_h5_path, "w", libver="latest") as handle:
        handle.create_virtual_dataset("pixels", pixel_layout)
        handle.create_virtual_dataset("state", state_layout)
        handle.create_virtual_dataset("action", action_layout)
        handle.create_virtual_dataset("episode_idx", episode_idx_layout)
        handle.create_virtual_dataset("step_idx", step_idx_layout)
        handle.create_dataset("ep_len", data=np.asarray(ep_lens, dtype=np.int32))
        handle.create_dataset("ep_offset", data=np.asarray(ep_offsets, dtype=np.int64))
    manifest = {
        "schema_version": "wm_candidate_selection.lewm_export_manifest.v3",
        "split_name": str(split_name),
        "data_dir": str(data_dir),
        "episodes_h5": str(merged_h5_path),
        "episode_index_jsonl": str(merged_index_path),
        "task_filter": sorted(task_filter),
        "episode_filter": sorted(episode_filter),
        "selection_file": None if selection_file is None else str(selection_file),
        "selection_top_episodes": int(selection_top_episodes),
        "selection_require_non_act": bool(selection_require_non_act),
        "selected_task_episode_pairs": [[task, episode_id] for task, episode_id in selected_pairs],
        "num_episodes": int(len(ep_lens)),
        "num_rows": int(total_rows),
        "image_size": int(image_size),
        "action_keys": list(action_keys),
        "state_dim_per_key": int(state_dim_per_key),
        "action_dim": int(action_dim),
        "max_episodes": int(max_episodes),
        "max_rows": int(max_rows),
        "max_frames_per_episode": int(max_frames_per_episode),
        "missing_pairs_ignored": int(missing_pairs_ignored),
        "num_shards": int(len(shard_dirs)),
        "compression": str(compression).lower(),
        "shard_dirs": [str(path) for path in shard_dirs],
        "sharded_layout": "virtual_hdf5",
        "notes": [
            "Bounded contiguous episode export for a future LeWM pilot.",
            "Actions are per-step bimanual policy-state deltas derived from consecutive frames.",
            "This export is offline-only and does not replace the current JEPA-WM pipeline.",
            (
                "Row-level alignment datasets episode_idx and step_idx are include"
                "d for future LeWM-to-benchmark mapping."
            ),
            (
                "The top-level episodes.h5 is a virtual dataset that stitches shar"
                "d-local exports into the canonical LeWM contract."
            ),
        ],
    }
    merged_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    elapsed_s = time.time() - start_time
    _write_json(
        progress_path,
        {
            "status": "completed",
            "phase": "assemble",
            "episodes_done": int(len(ep_lens)),
            "episodes_total": int(len(ep_lens)),
            "rows_written": int(total_rows),
            "rows_total": int(total_rows),
            "elapsed_s": float(elapsed_s),
        },
    )
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = ArgumentParser(
        description="Export bounded contiguous EgoDex episodes for a LeWM pilot"
    )
    parser.add_argument("--split_name", type=str, default="train_part1")
    parser.add_argument("--data_dir", type=Path, default=None)
    parser.add_argument("--output_root", type=Path, default=None)
    parser.add_argument("--run_name", type=str, default="lewm_pilot_export")
    parser.add_argument("--task_filter", type=str, default=None)
    parser.add_argument("--episode_ids", type=str, default=None)
    parser.add_argument("--selection_file", type=Path, default=None)
    parser.add_argument("--selection_top_episodes", type=int, default=0)
    parser.add_argument("--selection_require_non_act", action="store_true")
    parser.add_argument("--max_episodes", type=int, default=8)
    parser.add_argument("--max_rows", type=int, default=0)
    parser.add_argument("--max_frames_per_episode", type=int, default=128)
    parser.add_argument("--image_size", type=int, default=96)
    parser.add_argument("--action_keys", type=str, default=",".join(DEFAULT_ACTION_KEYS))
    parser.add_argument(
        "--state_dim_per_key",
        type=int,
        default=9,
        help="State dimension per action key (default: 9 for EgoDex)",
    )
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--compression", type=str, default="none")
    parser.add_argument("--progress_every_episodes", type=int, default=50)
    parser.add_argument("--progress_every_rows", type=int, default=25000)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = BenchmarkPaths.from_env()
    data_dir = (
        args.data_dir if args.data_dir is not None else paths.egodex_raw / str(args.split_name)
    )
    output_root = (
        args.output_root
        if args.output_root is not None
        else paths.runs_root / "egodex" / "lewm_export"
    )
    out_dir = (
        Path(output_root)
        / str(args.split_name)
        / str(args.run_name)
        / time.strftime("%Y%m%d-%H%M%S")
    )
    if out_dir.exists() and (not bool(args.force)):
        raise FileExistsError(
            f"Refusing to overwrite existing export dir without --force: {out_dir}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    action_keys = _parse_csv(args.action_keys)
    task_filter = _task_filter(args.task_filter)
    episode_filter = _episode_filter(args.episode_ids)
    selected_pairs = _selection_pairs(
        args.selection_file,
        top_episodes=int(args.selection_top_episodes),
        require_non_act=bool(args.selection_require_non_act),
    )
    episodes, missing = discover_episodes(Path(data_dir))
    if task_filter:
        episodes = [ep for ep in episodes if str(ep.task) in task_filter]
    if episode_filter:
        episodes = [ep for ep in episodes if str(ep.episode_id) in episode_filter]
    if selected_pairs:
        selected_pair_set = set(selected_pairs)
        episodes = [
            ep for ep in episodes if (str(ep.task), str(ep.episode_id)) in selected_pair_set
        ]
    if not episodes:
        raise RuntimeError(f"No paired episodes found under {data_dir} after task filtering")
    lengths = compute_episode_lengths(episodes, transform_key=str(action_keys[-1]))
    episodes = sorted(episodes, key=lambda ep: (str(ep.task), str(ep.episode_id)))
    selected: list[dict[str, Any]] = []
    selected_rows = 0
    for ep in episodes:
        if int(args.max_episodes) > 0 and len(selected) >= int(args.max_episodes):
            break
        total_t = int(lengths[ep.task, ep.episode_id])
        kept = (
            min(total_t, int(args.max_frames_per_episode))
            if int(args.max_frames_per_episode) > 0
            else total_t
        )
        if int(args.max_rows) > 0:
            remaining = int(args.max_rows) - int(selected_rows)
            if remaining <= 0:
                break
            kept = min(int(kept), int(remaining))
        if kept < 2:
            continue
        selected_rows += int(kept)
        selected.append(
            {
                "task": str(ep.task),
                "episode_id": str(ep.episode_id),
                "hdf5_path": str(ep.hdf5_path),
                "mp4_path": str(ep.mp4_path),
                "kept_frames": int(kept),
                "source_frames": int(total_t),
            }
        )
    if not selected:
        raise RuntimeError("No episodes remained after applying max frame limits")
    progress_path = out_dir / "progress.json"
    start_time = time.time()
    total_rows = int(sum((int(row["kept_frames"]) for row in selected)))
    _write_json(
        progress_path,
        {
            "status": "running",
            "phase": "plan",
            "episodes_done": 0,
            "episodes_total": int(len(selected)),
            "rows_written": 0,
            "rows_total": int(total_rows),
            "elapsed_s": 0.0,
        },
    )
    shard_groups = _build_shard_plan(selected, num_shards=max(1, int(args.num_shards)))
    shard_root = out_dir / "shards"
    shard_root.mkdir(parents=True, exist_ok=True)
    futures: dict[concurrent.futures.Future[dict[str, Any]], tuple[int, Path, int, int]] = {}
    last_print = 0.0
    print(
        f"LeWM export plan | "
        f"episodes={len(selected)} | "
        f"rows={total_rows} | "
        f"num_shards={len(shard_groups)} | "
        f"compression={str(args.compression).lower()}"
    )
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(shard_groups)) as executor:
        for shard_idx, shard_episodes in enumerate(shard_groups):
            shard_dir = shard_root / f"shard_{int(shard_idx):03d}"
            future = executor.submit(
                _write_shard,
                shard_idx=int(shard_idx),
                shard_dir=shard_dir,
                episodes=shard_episodes,
                action_keys=action_keys,
                state_dim_per_key=int(args.state_dim_per_key),
                image_size=int(args.image_size),
                compression=str(args.compression),
                progress_every_episodes=int(args.progress_every_episodes),
                progress_every_rows=int(args.progress_every_rows),
            )
            shard_rows = int(sum((int(row["kept_frames"]) for row in shard_episodes)))
            futures[future] = (int(shard_idx), shard_dir, len(shard_episodes), shard_rows)
        while futures:
            done, pending = concurrent.futures.wait(
                list(futures.keys()), timeout=15.0, return_when=concurrent.futures.FIRST_COMPLETED
            )
            completed_episodes = 0
            completed_rows = 0
            for future, (_, shard_dir, _, shard_rows) in list(futures.items()):
                progress_file = shard_dir / "progress.json"
                if future.done():
                    completed_rows += int(shard_rows)
                    try:
                        payload = _read_json(progress_file)
                        completed_episodes += int(payload.get("episodes_total", 0))
                    except Exception:
                        pass
                    continue
                if progress_file.exists():
                    try:
                        payload = _read_json(progress_file)
                        completed_episodes += int(payload.get("episodes_done", 0))
                        completed_rows += int(payload.get("rows_written", 0))
                    except Exception:
                        pass
            elapsed_s = time.time() - start_time
            _write_json(
                progress_path,
                {
                    "status": "running",
                    "phase": "write_shards",
                    "episodes_done": int(completed_episodes),
                    "episodes_total": int(len(selected)),
                    "rows_written": int(completed_rows),
                    "rows_total": int(total_rows),
                    "elapsed_s": float(elapsed_s),
                },
            )
            if time.time() - last_print >= 15.0:
                eta = _safe_eta(completed_rows, total_rows, elapsed_s)
                size_bytes = sum(
                    (
                        path.stat().st_size
                        for path in shard_root.glob("shard_*/episodes.h5")
                        if path.exists()
                    )
                )
                rows_per_sec = float(completed_rows) / max(elapsed_s, 1e-06)
                print(
                    f"progress | "
                    f"episodes {completed_episodes}/{len(selected)} | "
                    f"rows {completed_rows}/{total_rows} | "
                    f"rows_per_s={rows_per_sec:.1f} | "
                    f"shard_bytes={size_bytes / 1024**3:.2f} GiB | "
                    f"eta={_fmt_eta(eta)}"
                )
                last_print = time.time()
            for future in done:
                shard_idx, _, shard_eps, shard_rows = futures.pop(future)
                result = future.result()
                print(
                    f"shard complete | "
                    f"idx={shard_idx} | "
                    f"episodes={shard_eps} | "
                    f"rows={shard_rows} | "
                    f"elapsed_s={float(result['elapsed_s']):.1f}"
                )
    _write_json(
        progress_path,
        {
            "status": "running",
            "phase": "assemble",
            "episodes_done": int(len(selected)),
            "episodes_total": int(len(selected)),
            "rows_written": int(total_rows),
            "rows_total": int(total_rows),
            "elapsed_s": float(time.time() - start_time),
        },
    )
    final_dir = _assemble_virtual_export(
        out_dir=out_dir,
        shard_dirs=[shard_root / f"shard_{int(idx):03d}" for idx in range(len(shard_groups))],
        split_name=str(args.split_name),
        data_dir=Path(data_dir),
        task_filter=task_filter,
        episode_filter=episode_filter,
        selection_file=args.selection_file,
        selection_top_episodes=int(args.selection_top_episodes),
        selection_require_non_act=bool(args.selection_require_non_act),
        selected_pairs=selected_pairs,
        action_keys=action_keys,
        state_dim_per_key=int(args.state_dim_per_key),
        max_episodes=int(args.max_episodes),
        max_rows=int(args.max_rows),
        max_frames_per_episode=int(args.max_frames_per_episode),
        image_size=int(args.image_size),
        missing_pairs_ignored=int(missing),
        progress_path=progress_path,
        start_time=start_time,
        compression=str(args.compression),
    )
    print(final_dir)


if __name__ == "__main__":
    main()
