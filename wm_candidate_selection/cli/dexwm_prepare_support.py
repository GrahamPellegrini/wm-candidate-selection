"""Build a frozen, path-corrected, training-only DexWM support index."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from wm_candidate_selection.data.pipeline import load_windows


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _window_id(window: Any) -> str:
    return f"{window.task}/{window.episode_id}/{int(window.t0)}"


def _select_support_windows(windows: Sequence[Any], *, per_task_limit: int, seed: int) -> list[Any]:
    by_id = {_window_id(window): window for window in windows}
    ids = list(by_id)
    np.random.default_rng(int(seed)).shuffle(ids)
    per_task: Counter[str] = Counter()
    selected: list[Any] = []
    for window_id in ids:
        task = window_id.split("/", 1)[0]
        if per_task[task] >= int(per_task_limit):
            continue
        selected.append(by_id[window_id])
        per_task[task] += 1
    return selected


def _repair_paths(
    windows: Sequence[Any], *, host_raw_root: Path, stored_raw_root: Path
) -> tuple[list[Any], Counter[str]]:
    episode_part: dict[tuple[str, str], str] = {}
    counts: Counter[str] = Counter()
    repaired: list[Any] = []
    for window in windows:
        task = str(window.task)
        episode = str(window.episode_id)
        key = (task, episode)
        part = episode_part.get(key)
        if part is None:
            matches = [
                name
                for name in ("train_part1", "train_part2", "train_part3")
                if (host_raw_root / name / task / f"{episode}.mp4").is_file()
                and (host_raw_root / name / task / f"{episode}.hdf5").is_file()
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Episode {task}/{episode} maps to {len(matches)} raw parts: {matches}"
                )
            part = matches[0]
            episode_part[key] = part
            counts[part] += 1
        base = stored_raw_root / part / task / episode
        repaired.append(
            replace(window, mp4_path=base.with_suffix(".mp4"), hdf5_path=base.with_suffix(".hdf5"))
        )
    return (repaired, counts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze a globally retrieved, training-only DexWM support subset"
    )
    parser.add_argument("--windows-pkl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--host-raw-root", type=Path, required=True
    )
    parser.add_argument("--stored-raw-root", type=Path, default=Path("/datasets/egodex/raw"))
    parser.add_argument("--per-task-limit", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if int(args.per_task_limit) < 1:
        raise ValueError("--per-task-limit must be positive")
    windows = list(load_windows(args.windows_pkl))
    repaired, episode_counts = _repair_paths(
        windows, host_raw_root=args.host_raw_root, stored_raw_root=args.stored_raw_root
    )
    selected = _select_support_windows(
        repaired, per_task_limit=int(args.per_task_limit), seed=int(args.seed)
    )
    selected_ids = [_window_id(window) for window in selected]
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError("Selected support window IDs are not unique")
    canonical_ids = ("\n".join(selected_ids) + "\n").encode("utf-8")
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=False)
    full_path = output_dir / "training_windows_path_corrected.pkl"
    subset_path = output_dir / "support_windows_seed42_cap256.pkl"
    ids_path = output_dir / "support_window_ids.txt"
    with full_path.open("wb") as handle:
        pickle.dump(repaired, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with subset_path.open("wb") as handle:
        pickle.dump(selected, handle, protocol=pickle.HIGHEST_PROTOCOL)
    ids_path.write_bytes(canonical_ids)
    selected_counts = Counter((str(window.task) for window in selected))
    manifest = {
        "schema_version": "wact.dexwm_support_selection.v1",
        "source_windows_pkl": str(args.windows_pkl),
        "source_windows_sha256": _file_sha256(args.windows_pkl),
        "source_window_count": len(windows),
        "source_task_count": len({str(window.task) for window in repaired}),
        "episode_counts_by_source_part": dict(sorted(episode_counts.items())),
        "all_episodes_uniquely_resolved": True,
        "stored_raw_root": str(args.stored_raw_root),
        "support_seed": int(args.seed),
        "support_windows_per_task_cap": int(args.per_task_limit),
        "support_task_scoped": False,
        "support_retrieval": "global",
        "support_construction_order": (
            "numpy_default_rng_seed_shuffle_then_first_per_task_cap_then_global_retrieval"
        ),
        "selected_window_count": len(selected),
        "selected_task_counts": dict(sorted(selected_counts.items())),
        "selected_ids_sha256": hashlib.sha256(canonical_ids).hexdigest(),
        "path_corrected_windows_pkl": str(full_path),
        "path_corrected_windows_sha256": _file_sha256(full_path),
        "support_windows_pkl": str(subset_path),
        "support_windows_sha256": _file_sha256(subset_path),
        "support_ids_path": str(ids_path),
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
