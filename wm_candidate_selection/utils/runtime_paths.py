from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Iterable, TypeVar

T = TypeVar("T")


def _path_pairs() -> list[tuple[Path, Path]]:
    # Only remap explicitly configured roots. No machine-specific guesses.
    pairs = []
    for source, target in (
        ("SOURCE_DATA_ROOT", "DATA_ROOT"),
        ("SOURCE_OUTPUT_ROOT", "OUTPUT_ROOT"),
    ):
        if os.environ.get(source) and os.environ.get(target):
            pairs.append((Path(os.environ[source]), Path(os.environ[target])))
    return pairs


def normalize_path_for_runtime(path: Path | str) -> Path:
    """Resolve equivalent host/runtime dataset and run paths in either direction."""
    original = Path(path)
    if original.exists():
        return original

    text = str(original)
    for host_root, runtime_root in _path_pairs():
        host_text = str(host_root)
        if text == host_text or text.startswith(host_text + "/"):
            candidate = Path(str(runtime_root) + text[len(host_text) :])
            if candidate.exists():
                return candidate
    for host_root, runtime_root in _path_pairs():
        runtime_text = str(runtime_root)
        if text == runtime_text or text.startswith(runtime_text + "/"):
            candidate = Path(str(host_root) + text[len(runtime_text) :])
            if candidate.exists():
                return candidate
    return original


def normalize_window_ref_paths(window: T) -> T:
    hdf5_path = getattr(window, "hdf5_path", None)
    mp4_path = getattr(window, "mp4_path", None)
    updates = {}
    if hdf5_path is not None:
        updates["hdf5_path"] = normalize_path_for_runtime(hdf5_path)
    if mp4_path is not None:
        updates["mp4_path"] = normalize_path_for_runtime(mp4_path)
    if not updates:
        return window
    return replace(window, **updates)


def normalize_window_refs(windows: Iterable[T]) -> list[T]:
    return [normalize_window_ref_paths(window) for window in windows]
