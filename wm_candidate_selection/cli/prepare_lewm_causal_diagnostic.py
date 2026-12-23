"""Prepare lewm causal diagnostic: command arguments and benchmark operation."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np

from wm_candidate_selection.policy.shared.data import load_windows, window_id_of
from wm_candidate_selection.world_model.evaluation_contract import file_sha256


def _stable_key(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def _window_parts(window_id: str) -> tuple[str, str, int]:
    task, episode_id, t0 = str(window_id).rsplit("/", 2)
    return (task, episode_id, int(t0))


def _round_robin_unique_episodes(
    rows_by_task: dict[str, list[dict[str, Any]]], *, count: int, seed: int
) -> list[dict[str, Any]]:
    queues: dict[str, deque[dict[str, Any]]] = {}
    for task, rows in rows_by_task.items():
        ordered = sorted(rows, key=lambda row: _stable_key(seed, str(row["window_id"])))
        queues[task] = deque(ordered)
    tasks = sorted(queues, key=lambda task: _stable_key(seed, task))
    selected: list[dict[str, Any]] = []
    selected_episodes: set[str] = set()
    while len(selected) < count:
        progressed = False
        for task in tasks:
            queue = queues[task]
            while queue:
                row = queue.popleft()
                episode_key = f"{row['task']}/{row['episode_id']}"
                if episode_key in selected_episodes:
                    continue
                selected.append(row)
                selected_episodes.add(episode_key)
                progressed = True
                break
            if len(selected) >= count:
                break
        if not progressed:
            raise ValueError(f"Only {len(selected)} unique episodes available; requested {count}")
    return selected


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze bounded LeWM causal diagnostic and support selections"
    )
    parser.add_argument("--candidate-run-dir", type=Path, required=True)
    parser.add_argument("--windows-pkl", type=Path, required=True)
    parser.add_argument("--episode-split-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--diagnostic-windows", type=int, default=512)
    parser.add_argument("--support-windows", type=int, default=512)
    parser.add_argument("--max-source-frame", type=int, default=128)
    parser.add_argument("--obs-len", type=int, default=16)
    parser.add_argument("--pred-len", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    candidate_path = args.candidate_run_dir / "candidates.jsonl"
    source_manifest_path = args.candidate_run_dir / "manifest.json"
    split_manifest = json.loads(args.episode_split_manifest.read_text(encoding="utf-8"))
    eval_episodes = set((str(value) for value in split_manifest["eval_episode_ids"]))
    train_episodes = set((str(value) for value in split_manifest["train_episode_ids"]))
    if eval_episodes.intersection(train_episodes):
        raise ValueError("Episode split manifest contains train/eval overlap")
    windows = load_windows(str(args.windows_pkl))
    windows_by_id = {window_id_of(window): window for window in windows}
    max_t0 = int(args.max_source_frame) - int(args.obs_len) - int(args.pred_len)
    pool_k = None
    candidate_rows_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with candidate_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            window_id = str(payload.get("window_id", ""))
            task, episode_id, t0 = _window_parts(window_id)
            episode_key = f"{task}/{episode_id}"
            candidates = payload.get("candidates")
            if episode_key not in eval_episodes or t0 > max_t0 or window_id not in windows_by_id:
                continue
            if not isinstance(candidates, list) or len(candidates) < 2:
                raise ValueError(f"Candidate row {line_number} requires at least two candidates")
            if pool_k is None:
                pool_k = len(candidates)
            elif len(candidates) != pool_k:
                raise ValueError("Inconsistent candidate count")
            shapes = {
                tuple(np.asarray(candidate["chunk"], dtype=np.float32).shape)
                for candidate in candidates
            }
            finite = all(
                (
                    np.all(np.isfinite(np.asarray(candidate["chunk"], dtype=np.float32)))
                    for candidate in candidates
                )
            )
            if shapes != {(int(args.pred_len), 18)} or not finite:
                raise ValueError(f"Invalid candidates for {window_id}")
            candidate_rows_by_task[task].append(
                {
                    "window_id": window_id,
                    "task": task,
                    "episode_id": episode_id,
                    "t0": t0,
                    "payload": payload,
                }
            )
    diagnostic = _round_robin_unique_episodes(
        candidate_rows_by_task, count=int(args.diagnostic_windows), seed=int(args.seed)
    )
    diagnostic_episode_keys = {f"{row['task']}/{row['episode_id']}" for row in diagnostic}
    support_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for window_id, window in windows_by_id.items():
        task, episode_id, t0 = _window_parts(window_id)
        episode_key = f"{task}/{episode_id}"
        if (
            episode_key not in train_episodes
            or episode_key in diagnostic_episode_keys
            or t0 > max_t0
        ):
            continue
        support_by_task[task].append(
            {"window_id": window_id, "task": task, "episode_id": episode_id, "t0": t0}
        )
    support = _round_robin_unique_episodes(
        support_by_task, count=int(args.support_windows), seed=int(args.seed) + 1
    )
    support_episode_keys = {f"{row['task']}/{row['episode_id']}" for row in support}
    overlap = diagnostic_episode_keys.intersection(support_episode_keys)
    if overlap:
        raise ValueError(f"Diagnostic/support episode overlap: {sorted(overlap)[:5]}")
    diagnostic_candidates = [dict(row["payload"]) for row in diagnostic]
    diagnostic_selection = [
        {
            "window_id": row["window_id"],
            "meta": {"task": row["task"], "episode_id": row["episode_id"], "t0": int(row["t0"])},
        }
        for row in diagnostic
    ]
    support_selection = [
        {
            "window_id": row["window_id"],
            "meta": {"task": row["task"], "episode_id": row["episode_id"], "t0": int(row["t0"])},
        }
        for row in support
    ]
    _write_jsonl(args.output_dir / "candidates.jsonl", diagnostic_candidates)
    _write_jsonl(args.output_dir / "diagnostic_selection.jsonl", diagnostic_selection)
    _write_jsonl(args.output_dir / "support_selection.jsonl", support_selection)
    (args.output_dir / "window_ids.txt").write_text(
        "\n".join((row["window_id"] for row in diagnostic)) + "\n", encoding="utf-8"
    )
    (args.output_dir / "diagnostic_episode_ids.txt").write_text(
        "\n".join(sorted(diagnostic_episode_keys)) + "\n", encoding="utf-8"
    )
    (args.output_dir / "support_episode_ids.txt").write_text(
        "\n".join(sorted(support_episode_keys)) + "\n", encoding="utf-8"
    )
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    manifest = {
        "schema_version": "wm_candidate_selection.lewm_causal_diagnostic_selection.v1",
        "evaluation_role": "training_split_diagnostic",
        "seed": int(args.seed),
        "diagnostic_windows": len(diagnostic),
        "support_windows": len(support),
        "diagnostic_unique_episodes": len(diagnostic_episode_keys),
        "support_unique_episodes": len(support_episode_keys),
        "support_evaluation_episode_overlap_count": 0,
        "obs_len": int(args.obs_len),
        "pred_len": int(args.pred_len),
        "max_source_frame": int(args.max_source_frame),
        "max_t0": int(max_t0),
        "candidate_source": "diffusion_frozen_validation",
        "source_candidate_run_dir": str(args.candidate_run_dir),
        "source_candidate_sha256": file_sha256(candidate_path),
        "source_candidate_manifest_sha256": file_sha256(source_manifest_path),
        "source_validation_only": source_manifest.get("validation_only"),
        "windows_pkl": str(args.windows_pkl),
        "windows_pkl_sha256": file_sha256(args.windows_pkl),
        "episode_split_manifest": str(args.episode_split_manifest),
        "episode_split_manifest_sha256": file_sha256(args.episode_split_manifest),
        "candidate_selection_uses_future_frames": False,
        "candidate_selection_uses_target_actions": False,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output_dir)


if __name__ == "__main__":
    main()
