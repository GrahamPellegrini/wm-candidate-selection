"""Shared artifact identity and support/evaluation separation contracts."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def window_episode_source(window: Any) -> str:
    for field_name in ("hdf5_path", "mp4_path"):
        value = getattr(window, field_name, None)
        if value:
            return str(Path(str(value)).resolve())
    task = str(getattr(window, "task", ""))
    episode_id = str(getattr(window, "episode_id", ""))
    if task and episode_id:
        return f"{task}/{episode_id}"
    raise ValueError(f"Cannot determine episode source for window {window!r}")


def assert_disjoint_episode_sources(
    evaluation_windows: Iterable[Any],
    support_windows: Iterable[Any],
) -> int:
    evaluation_sources = {window_episode_source(window) for window in evaluation_windows}
    support_sources = {window_episode_source(window) for window in support_windows}
    overlap = evaluation_sources.intersection(support_sources)
    if overlap:
        preview = ", ".join(sorted(overlap)[:5])
        raise ValueError(
            "Training-only support overlaps evaluation episode sources "
            f"({len(overlap)} overlap(s)): {preview}"
        )
    return 0

