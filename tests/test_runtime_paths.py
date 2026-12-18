from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from wm_candidate_selection.utils.runtime_paths import (
    normalize_path_for_runtime,
    normalize_window_refs,
)


@dataclass(frozen=True)
class _Window:
    hdf5_path: Path
    mp4_path: Path


def test_normalize_runtime_dataset_path_back_to_host(tmp_path: Path, monkeypatch) -> None:
    host_root = tmp_path / "host_datasets"
    runtime_root = tmp_path / "runtime_datasets"
    host_hdf5 = host_root / "egodex" / "raw" / "task" / "1.hdf5"
    host_mp4 = host_root / "egodex" / "raw" / "task" / "1.mp4"
    host_hdf5.parent.mkdir(parents=True)
    host_hdf5.touch()
    host_mp4.touch()
    monkeypatch.setenv("SOURCE_DATA_ROOT", str(host_root))
    monkeypatch.setenv("DATA_ROOT", str(runtime_root))

    assert (
        normalize_path_for_runtime(runtime_root / "egodex" / "raw" / "task" / "1.hdf5") == host_hdf5
    )
    [window] = normalize_window_refs(
        [
            _Window(
                hdf5_path=runtime_root / "egodex" / "raw" / "task" / "1.hdf5",
                mp4_path=runtime_root / "egodex" / "raw" / "task" / "1.mp4",
            )
        ]
    )
    assert window.hdf5_path == host_hdf5
    assert window.mp4_path == host_mp4
