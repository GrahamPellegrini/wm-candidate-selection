from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Iterable, Sequence

from wm_candidate_selection.data.indexer import WindowRef
from wm_candidate_selection.data.pipeline import load_windows
from wm_candidate_selection.evaluation.run_io import load_episode_split_manifest
from wm_candidate_selection.world_model.evaluation_contract import file_sha256

VALIDATION_OUTPUT_COMPONENT = "curriculum_validation"


def episode_key(window: WindowRef) -> str:
    return f"{window.task}/{window.episode_id}"


def window_key(window: WindowRef) -> str:
    return f"{window.task}/{window.episode_id}/{int(window.t0)}"


def _write_lines(path: Path, rows: Iterable[str]) -> None:
    values = [str(row).strip() for row in rows if str(row).strip()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{row}\n" for row in values), encoding="utf-8")


def _atomic_pickle(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def assert_training_derived_windows(windows: Sequence[WindowRef]) -> None:
    bad = [window_key(window) for window in windows if "test" in Path(str(window.hdf5_path)).parts]
    if bad:
        raise ValueError(
            f"Validation-only evaluation contains {len(bad)} canonical test windows: {bad[:5]}"
        )


def assert_validation_output_root(path: Path) -> None:
    if VALIDATION_OUTPUT_COMPONENT not in Path(path).parts:
        raise ValueError(
            f"Validation-only output must live under '{VALIDATION_OUTPUT_COMPONENT}': {path}"
        )


def assert_exact_validation_ids(
    *,
    selected_ids: Sequence[str],
    episode_split_manifest: Path,
) -> None:
    split = load_episode_split_manifest(episode_split_manifest)
    expected = [str(item) for item in split.get("eval_window_ids", [])]
    selected = [str(item) for item in selected_ids]
    if selected != expected:
        missing = len(set(expected) - set(selected))
        unexpected = len(set(selected) - set(expected))
        raise ValueError(
            "Selected windows do not exactly match frozen validation order "
            f"(selected={len(selected)}, expected={len(expected)}, "
            f"missing={missing}, unexpected={unexpected})"
        )


def prepare_downstream_validation_bundle(
    *,
    windows_pkl: Path,
    episode_split_manifest: Path,
    output_dir: Path,
) -> Path:
    root = Path(output_dir)
    assert_validation_output_root(root)
    windows = load_windows(windows_pkl)
    assert_training_derived_windows(windows)
    split = load_episode_split_manifest(episode_split_manifest)
    train_episode_ids = {str(item) for item in split.get("train_episode_ids", [])}
    eval_episode_ids = {str(item) for item in split.get("eval_episode_ids", [])}
    if not train_episode_ids or not eval_episode_ids:
        raise ValueError("Frozen split requires non-empty train and validation episodes")
    overlap = train_episode_ids & eval_episode_ids
    if overlap:
        raise ValueError(f"Frozen train/validation episodes overlap: {len(overlap)}")

    support_windows = [window for window in windows if episode_key(window) in train_episode_ids]
    validation_windows = [window for window in windows if episode_key(window) in eval_episode_ids]
    if len(support_windows) + len(validation_windows) != len(windows):
        raise ValueError("Frozen split does not cover the complete cumulative window index")
    expected_validation_ids = [str(item) for item in split.get("eval_window_ids", [])]
    actual_validation_ids = [window_key(window) for window in validation_windows]
    if actual_validation_ids != expected_validation_ids:
        raise ValueError("Validation window ordering differs from frozen split manifest")

    support_windows_path = root / "support" / "training_only_windows.pkl"
    validation_ids_path = root / "validation" / "validation_window_ids.txt"
    support_ids_path = root / "support" / "training_only_window_ids.txt"
    _atomic_pickle(support_windows_path, support_windows)
    _write_lines(validation_ids_path, actual_validation_ids)
    _write_lines(support_ids_path, (window_key(window) for window in support_windows))

    manifest = {
        "schema_version": "wm_candidate_selection.vjepa2_ac_downstream_validation_bundle.v1",
        "scope": "training-derived validation only; canonical test prohibited",
        "windows_pkl": str(windows_pkl),
        "windows_pkl_sha256": file_sha256(windows_pkl),
        "episode_split_manifest": str(episode_split_manifest),
        "episode_split_manifest_sha256": file_sha256(episode_split_manifest),
        "support_windows_pkl": str(support_windows_path),
        "support_windows_pkl_sha256": file_sha256(support_windows_path),
        "support_window_ids_file": str(support_ids_path),
        "support_window_ids_sha256": file_sha256(support_ids_path),
        "validation_window_ids_file": str(validation_ids_path),
        "validation_window_ids_sha256": file_sha256(validation_ids_path),
        "num_total_windows": int(len(windows)),
        "num_support_windows": int(len(support_windows)),
        "num_validation_windows": int(len(validation_windows)),
        "num_support_episodes": int(len(train_episode_ids)),
        "num_validation_episodes": int(len(eval_episode_ids)),
        "support_validation_episode_overlap_count": 0,
        "canonical_test_windows": 0,
    }
    manifest_path = root / "downstream_validation_bundle.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path
