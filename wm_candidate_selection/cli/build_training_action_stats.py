#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np

from wm_candidate_selection.data.indexer import discover_episodes
from wm_candidate_selection.policy.shared.constants import DEFAULT_ACTION_KEYS
from wm_candidate_selection.policy.shared.transforms import stack_policy_state_targets
from wm_candidate_selection.world_model.evaluation_contract import file_sha256


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reconstruct exact training-only action statistics"
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-frames-per-episode", type=int, default=128)
    parser.add_argument(
        "--action-keys",
        default=",".join(DEFAULT_ACTION_KEYS),
    )
    parser.add_argument("--expected-episodes", type=int, default=195138)
    parser.add_argument("--expected-rows", type=int, default=21408345)
    parser.add_argument("--progress-every", type=int, default=5000)
    args = parser.parse_args()
    action_keys = tuple(
        value.strip() for value in args.action_keys.split(",") if value.strip()
    )
    episodes, missing = discover_episodes(args.data_dir)
    episodes = sorted(episodes, key=lambda row: (str(row.task), str(row.episode_id)))
    if missing:
        raise ValueError(f"Raw training data has {missing} missing episode pairs")

    total_sum = np.zeros(18, dtype=np.float64)
    total_sumsq = np.zeros(18, dtype=np.float64)
    action_min = np.full(18, np.inf, dtype=np.float64)
    action_max = np.full(18, -np.inf, dtype=np.float64)
    total_rows = 0
    started = time.time()
    for episode_index, episode in enumerate(episodes, start=1):
        with h5py.File(episode.hdf5_path, "r") as handle:
            length = min(
                int(handle[action_keys[-1]].shape[0]),
                int(args.max_frames_per_episode),
            )
            state_rows = [
                np.asarray(handle[key][:length], dtype=np.float32)
                for key in action_keys
            ]
        states = stack_policy_state_targets(state_rows).astype(
            np.float32,
            copy=False,
        )
        actions = np.zeros_like(states, dtype=np.float32)
        if length > 1:
            actions[:-1] = states[1:] - states[:-1]
        values = actions.astype(np.float64, copy=False)
        total_sum += np.sum(values, axis=0)
        total_sumsq += np.sum(values * values, axis=0)
        action_min = np.minimum(action_min, np.min(values, axis=0))
        action_max = np.maximum(action_max, np.max(values, axis=0))
        total_rows += int(length)
        if (
            int(args.progress_every) > 0
            and episode_index % int(args.progress_every) == 0
        ):
            print(
                f"[training-action-stats] episodes={episode_index}/{len(episodes)} "
                f"rows={total_rows} elapsed_s={time.time() - started:.1f}",
                flush=True,
            )
    if len(episodes) != int(args.expected_episodes):
        raise ValueError(
            f"Episode count {len(episodes)} != expected {args.expected_episodes}"
        )
    if total_rows != int(args.expected_rows):
        raise ValueError(f"Row count {total_rows} != expected {args.expected_rows}")
    mean = total_sum / total_rows
    variance = np.maximum(total_sumsq / total_rows - mean * mean, 0.0)
    std = np.maximum(np.sqrt(variance), 1e-6)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats_path = args.output_dir / "action_stats.npz"
    np.savez(
        stats_path,
        mean=mean.astype(np.float32)[None, :],
        std=std.astype(np.float32)[None, :],
        minimum=action_min.astype(np.float32)[None, :],
        maximum=action_max.astype(np.float32)[None, :],
        rows=np.asarray([total_rows], dtype=np.int64),
    )
    manifest = {
        "schema_version": "wm_candidate_selection.training_action_stats.v1",
        "data_dir": str(args.data_dir),
        "action_keys": list(action_keys),
        "max_frames_per_episode": int(args.max_frames_per_episode),
        "episodes": len(episodes),
        "rows": total_rows,
        "action_stats_path": str(stats_path),
        "action_stats_sha256": file_sha256(stats_path),
        "elapsed_seconds": float(time.time() - started),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(stats_path)


if __name__ == "__main__":
    main()
