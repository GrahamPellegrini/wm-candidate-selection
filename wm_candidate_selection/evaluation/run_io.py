from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from wm_candidate_selection.data.indexer import WindowRef


@dataclass(frozen=True)
class RunArtifacts:
    run_dir: Path
    manifest: dict[str, Any]
    metrics: dict[str, Any]
    decisions_by_window: dict[str, dict[str, Any]]


def episode_key(task: str, episode_id: str) -> str:
    return f"{str(task)}/{str(episode_id)}"


def window_id(window: WindowRef) -> str:
    return f"{window.task}/{window.episode_id}/{int(window.t0)}"


def build_episode_split(
    windows: Sequence[WindowRef],
    *,
    eval_ratio: float,
    seed: int,
) -> dict[str, Any]:
    if not 0.0 <= float(eval_ratio) < 1.0:
        raise ValueError(f"eval_ratio must be in [0, 1), got {eval_ratio}")

    episode_to_windows: dict[str, list[WindowRef]] = defaultdict(list)
    for window in windows:
        episode_to_windows[episode_key(window.task, window.episode_id)].append(window)

    episode_ids = sorted(episode_to_windows.keys())
    rng = random.Random(int(seed))
    rng.shuffle(episode_ids)
    num_eval_episodes = int(len(episode_ids) * float(eval_ratio))
    if float(eval_ratio) > 0.0 and num_eval_episodes == 0 and len(episode_ids) > 1:
        num_eval_episodes = 1

    eval_episode_ids = sorted(episode_ids[:num_eval_episodes])
    train_episode_ids = sorted(episode_ids[num_eval_episodes:])
    if not train_episode_ids:
        raise ValueError("Episode split produced an empty train set")

    train_episode_set = set(train_episode_ids)
    eval_episode_set = set(eval_episode_ids)
    train_window_ids = [
        window_id(window)
        for window in windows
        if episode_key(window.task, window.episode_id) in train_episode_set
    ]
    eval_window_ids = [
        window_id(window)
        for window in windows
        if episode_key(window.task, window.episode_id) in eval_episode_set
    ]

    return {
        "schema_version": "wm_candidate_selection.episode_split_manifest.v1",
        "seed": int(seed),
        "eval_ratio": float(eval_ratio),
        "num_total_episodes": int(len(episode_ids)),
        "num_train_episodes": int(len(train_episode_ids)),
        "num_eval_episodes": int(len(eval_episode_ids)),
        "num_total_windows": int(len(windows)),
        "num_train_windows": int(len(train_window_ids)),
        "num_eval_windows": int(len(eval_window_ids)),
        "train_episode_ids": train_episode_ids,
        "eval_episode_ids": eval_episode_ids,
        "train_window_ids": train_window_ids,
        "eval_window_ids": eval_window_ids,
    }


def load_episode_split_manifest(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if str(payload.get("schema_version", "")) != "wm_candidate_selection.episode_split_manifest.v1":
        raise ValueError(
            f"Unsupported episode split manifest schema: {payload.get('schema_version')}"
        )
    return payload


def split_windows_with_manifest(
    windows: Sequence[WindowRef],
    *,
    manifest: Mapping[str, Any],
) -> tuple[list[WindowRef], list[WindowRef], dict[str, Any]]:
    train_episode_ids = {str(item) for item in manifest.get("train_episode_ids", [])}
    eval_episode_ids = {str(item) for item in manifest.get("eval_episode_ids", [])}
    if not train_episode_ids:
        raise ValueError("Episode split manifest is missing train_episode_ids")
    train_windows = [
        window
        for window in windows
        if episode_key(window.task, window.episode_id) in train_episode_ids
    ]
    eval_windows = [
        window
        for window in windows
        if episode_key(window.task, window.episode_id) in eval_episode_ids
    ]
    if not train_windows:
        raise ValueError("Episode split manifest produced an empty train set")
    return (
        train_windows,
        eval_windows,
        {
            "num_total_windows": int(len(windows)),
            "num_train_windows": int(len(train_windows)),
            "num_eval_windows": int(len(eval_windows)),
            "num_total_episodes": int(
                manifest.get("num_total_episodes", len(train_episode_ids) + len(eval_episode_ids))
            ),
            "num_train_episodes": int(len(train_episode_ids)),
            "num_eval_episodes": int(len(eval_episode_ids)),
            "episode_split_manifest": str(manifest.get("_path", "")),
        },
    )


def write_lines(path: Path, rows: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(f"{str(row).strip()}\n" for row in rows if str(row).strip())
    path.write_text(text, encoding="utf-8")


def load_json_file(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_jsonl_by_window(path: str | Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    jsonl_path = Path(path)
    if not jsonl_path.exists():
        return rows
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            window_key = str(payload.get("window_id", "")).strip()
            if window_key:
                rows[window_key] = payload
    return rows


def load_run_artifacts(run_dir: str | Path, *, require_decisions: bool = True) -> RunArtifacts:
    root = Path(run_dir)
    manifest_path = root / "manifest.json"
    metrics_path = root / "metrics.json"
    decisions_path = root / "decisions.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest.json in run dir: {root}")
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics.json in run dir: {root}")
    manifest = load_json_file(manifest_path)
    decisions_by_window = load_jsonl_by_window(decisions_path)
    emitted_candidate_run_dir = manifest.get("emitted_candidate_run_dir")
    if require_decisions and not decisions_by_window and emitted_candidate_run_dir:
        emitted_root = Path(str(emitted_candidate_run_dir))
        if emitted_root != root:
            return load_run_artifacts(emitted_root, require_decisions=require_decisions)
    if require_decisions and not decisions_by_window:
        raise RuntimeError(f"No decisions found in {root}")
    return RunArtifacts(
        run_dir=root,
        manifest=manifest,
        metrics=load_json_file(metrics_path),
        decisions_by_window=decisions_by_window,
    )
