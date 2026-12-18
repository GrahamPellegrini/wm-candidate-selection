# src/data/indexer.py
"""
EgoDex indexing utilities.

What this file does (in 10 seconds):
- Finds valid episodes on disk (task -> episode_id with paired .hdf5 + .mp4)
- Writes an optional inventory CSV for reproducibility/debugging
- Builds a window index (WindowRef list) for training (obs/pred/stride)

Copyright (c) 2026 University of Malta
Developed by: RSO I Graham Pellegrini
Project: M.AI.ESTRO
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class EpisodeRef:
    """A single episode with paired assets."""

    task: str
    episode_id: str
    hdf5_path: Path
    mp4_path: Path


@dataclass(frozen=True)
class WindowRef:
    """A window into an episode (start time t0, total episode length T)."""

    task: str
    episode_id: str
    t0: int
    T: int
    hdf5_path: Path
    mp4_path: Path


def discover_episodes(data_dir: Path) -> Tuple[List[EpisodeRef], int]:
    """
    Scan data_dir for task folders containing paired episode_id.{hdf5,mp4}.

    Returns:
      episodes: list of EpisodeRef for valid pairs
      missing: count of unpaired entries (hdf5 without mp4 or vice versa)
    """
    data_dir = Path(data_dir)
    episodes: List[EpisodeRef] = []
    missing = 0

    tasks = sorted([p for p in data_dir.iterdir() if p.is_dir()])

    for task_dir in tasks:
        h5 = {p.stem: p for p in task_dir.glob("*.hdf5")}
        mp4 = {p.stem: p for p in task_dir.glob("*.mp4")}
        keys = sorted(set(h5) | set(mp4))

        for k in keys:
            if k in h5 and k in mp4:
                episodes.append(
                    EpisodeRef(
                        task=task_dir.name,
                        episode_id=k,
                        hdf5_path=h5[k],
                        mp4_path=mp4[k],
                    )
                )
            else:
                missing += 1

    return episodes, missing


def write_inventory_csv(episodes: Sequence[EpisodeRef], out_csv: Path) -> None:
    """
    Write a simple inventory CSV of discovered EpisodeRefs.

    Useful for:
    - reproducibility
    - debugging dataset structure
    - audit trail (what was used)
    """
    import csv

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for e in episodes:
        rows.append(
            {
                "task": e.task,
                "episode_id": e.episode_id,
                "hdf5_path": str(e.hdf5_path),
                "mp4_path": str(e.mp4_path),
                "hdf5_bytes": e.hdf5_path.stat().st_size if e.hdf5_path.exists() else None,
                "mp4_bytes": e.mp4_path.stat().st_size if e.mp4_path.exists() else None,
            }
        )

    if not rows:
        out_csv.write_text("")
        return

    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def build_window_index(
    episodes: Sequence[EpisodeRef],
    episode_T: Dict[Tuple[str, str], int],
    obs_len: int,
    pred_len: int,
    stride: int,
) -> List[WindowRef]:
    """
    Build window references for training.

    Window definition:
      - Observation: [t0 : t0+obs_len)
      - Prediction : [t0+obs_len : t0+obs_len+pred_len)

    So we require: t0 + obs_len + pred_len <= T
    """
    if min(int(obs_len), int(pred_len), int(stride)) <= 0:
        raise ValueError("obs_len, pred_len and stride must be positive")
    windows: List[WindowRef] = []
    span = int(obs_len) + int(pred_len)

    for e in episodes:
        T = int(episode_T[(e.task, e.episode_id)])
        if T < span:
            continue

        # start positions
        for t0 in range(0, T - span + 1, int(stride)):
            windows.append(
                WindowRef(
                    task=e.task,
                    episode_id=e.episode_id,
                    t0=int(t0),
                    T=T,
                    hdf5_path=e.hdf5_path,
                    mp4_path=e.mp4_path,
                )
            )

    return windows
