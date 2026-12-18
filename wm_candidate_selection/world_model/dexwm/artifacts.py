from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sha256(value: str | None, *, label: str) -> str:
    normalized = str(value or "").strip().lower()
    if len(normalized) != 64 or any(ch not in "0123456789abcdef" for ch in normalized):
        raise ValueError(f"{label} must be a 64-character lowercase SHA-256")
    return normalized


def _selection_hash(index_path: Path) -> tuple[str, int, dict[str, int]]:
    digest = hashlib.sha256()
    rows = 0
    source_counts: dict[str, int] = {}
    with index_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            if int(payload.get("row", -1)) != rows:
                raise ValueError(f"non-contiguous row in {index_path}: expected {rows}")
            window_id = str(payload.get("window_id") or "")
            if not window_id:
                raise ValueError(f"missing window_id at row {rows}")
            if "temporal_seed" not in payload:
                raise ValueError(f"missing temporal_seed at row {rows}")
            if int(payload.get("total_frames", 0)) <= 0:
                raise ValueError(f"missing or invalid total_frames at row {rows}")
            digest.update(window_id.encode("utf-8"))
            digest.update(b"\n")
            source = str(payload.get("source_part") or "")
            source_counts[source] = source_counts.get(source, 0) + 1
            rows += 1
    return digest.hexdigest(), rows, source_counts


def validate_dexwm_frames(
    extraction_dir: Path,
    *,
    expected_windows: int | None = None,
    expected_source_parts: set[str] | None = None,
    expected_selection_sha256: str | None = None,
) -> dict[str, Any]:
    extraction_dir = Path(extraction_dir)
    manifest = _read_json(extraction_dir / "manifest.json")
    if manifest.get("model_type") != "dexwm":
        raise ValueError(f"not a DexWM frame manifest: {extraction_dir}")
    if manifest.get("status") != "completed" or int(manifest.get("errors", -1)) != 0:
        raise ValueError(f"frame extraction is not clean and completed: {extraction_dir}")
    progress = _read_json(extraction_dir / "progress.json")
    if progress.get("status") != "completed" or int(progress.get("errors", -1)) != 0:
        raise ValueError(f"frame extraction progress is not clean and completed: {extraction_dir}")
    count = int(manifest["num_windows"])
    if expected_windows is not None and count != int(expected_windows):
        raise ValueError(f"frame count {count} != expected {expected_windows}")

    selection_sha256, index_rows, source_counts = _selection_hash(extraction_dir / "index.jsonl")
    if index_rows != count:
        raise ValueError(f"index rows {index_rows} != manifest windows {count}")
    if selection_sha256 != manifest.get("selection_sha256"):
        raise ValueError("frame selection hash mismatch")
    if selection_sha256 != progress.get("selection_sha256"):
        raise ValueError("frame progress selection hash mismatch")
    generation_id = str(manifest.get("phase2_generation_id") or "")
    if len(generation_id) != 32 or generation_id != progress.get("phase2_generation_id"):
        raise ValueError("frame extraction generation ID is missing or inconsistent")
    if expected_selection_sha256 is not None:
        expected_selection = _require_sha256(
            expected_selection_sha256,
            label="expected_selection_sha256",
        )
        if selection_sha256 != expected_selection:
            raise ValueError(
                f"frame selection {selection_sha256} != frozen protocol {expected_selection}"
            )
    if source_counts != {str(k): int(v) for k, v in manifest.get("source_part_counts", {}).items()}:
        raise ValueError("frame source-part counts do not match index")
    if expected_source_parts is not None and not expected_source_parts.issubset(
        {part for part, rows in source_counts.items() if rows > 0}
    ):
        raise ValueError(
            f"selection lacks expected source parts: {sorted(expected_source_parts)}; "
            f"observed={source_counts}"
        )

    expected = {
        "frames.npy": (
            count,
            int(manifest["T"]),
            int(manifest["img_height"]),
            int(manifest["img_width"]),
            3,
        ),
        "actions.npy": tuple(int(x) for x in manifest["actions_shape"]),
        "uv_kps.npy": tuple(int(x) for x in manifest["uv_kps_shape"]),
        "valid_kp.npy": (count, int(manifest["steps"]), int(manifest["num_hand_tip_keys"])),
        "rel_t.npy": (count, int(manifest["steps"])),
    }
    for name, shape in expected.items():
        array = np.load(extraction_dir / name, mmap_mode="r")
        if tuple(array.shape) != tuple(shape):
            raise ValueError(f"{name} shape {array.shape} != {shape}")
    sampled_rows = np.unique(np.linspace(0, count - 1, min(17, count), dtype=np.int64))
    sampled_frames = np.asarray(
        np.load(extraction_dir / "frames.npy", mmap_mode="r")[sampled_rows],
        dtype=np.float32,
    )
    if not np.isfinite(sampled_frames).all() or np.any(
        np.square(sampled_frames).mean(axis=(1, 2, 3, 4)) <= 1e-12
    ):
        raise ValueError("sampled frame rows are invalid")
    for name in ("actions.npy", "uv_kps.npy", "valid_kp.npy"):
        sample = np.asarray(
            np.load(extraction_dir / name, mmap_mode="r")[sampled_rows],
            dtype=np.float32,
        )
        if not np.isfinite(sample).all():
            raise ValueError(f"sampled {name} rows contain non-finite values")
    return {
        "status": "valid",
        "num_windows": count,
        "selection_sha256": selection_sha256,
        "phase2_generation_id": generation_id,
        "source_part_counts": source_counts,
        "sampled_rows": sampled_rows.tolist(),
    }


def validate_dexwm_features(
    extraction_dir: Path,
    *,
    expected_windows: int | None = None,
    require_wrist_se3: bool = False,
    require_native_augmentation: bool = True,
    sample_rows: int = 17,
    expected_selection_sha256: str | None = None,
    phase2_frames_dir: Path | None = None,
    full_token_scan: bool = False,
) -> dict[str, Any]:
    extraction_dir = Path(extraction_dir)
    manifest = _read_json(extraction_dir / "manifest.json")
    if manifest.get("model_type") != "dexwm_features":
        raise ValueError(f"not a DexWM feature manifest: {extraction_dir}")
    if manifest.get("status") != "completed" or int(manifest.get("errors", -1)) != 0:
        raise ValueError(f"feature extraction is not clean and completed: {extraction_dir}")
    progress = _read_json(extraction_dir / "progress.json")
    if progress.get("status") != "completed" or int(progress.get("errors", -1)) != 0:
        raise ValueError(
            f"feature extraction progress is not clean and completed: {extraction_dir}"
        )
    count = int(manifest["num_windows"])
    if expected_windows is not None and count != int(expected_windows):
        raise ValueError(f"feature count {count} != expected {expected_windows}")
    if require_native_augmentation and manifest.get("feature_augmentation") != "native_seeded":
        raise ValueError("canonical one-pass DexWM requires feature_augmentation=native_seeded")
    if progress.get("feature_augmentation") != manifest.get("feature_augmentation"):
        raise ValueError("feature progress augmentation mode mismatch")
    if int(progress.get("augmentation_seed", -1)) != int(manifest.get("augmentation_seed", -2)):
        raise ValueError("feature progress augmentation seed mismatch")
    for field in ("dinov2_weights_sha256", "dinov2_python_tree_sha256"):
        if len(str(manifest.get(field) or "")) != 64:
            raise ValueError(f"feature manifest lacks valid {field}")
    selection_sha256 = str(manifest.get("selection_sha256") or "")
    if len(selection_sha256) != 64 or selection_sha256 != manifest.get("phase2_selection_sha256"):
        raise ValueError("feature/Phase-2 selection hash mismatch")
    if selection_sha256 != progress.get("selection_sha256"):
        raise ValueError("feature progress selection hash mismatch")
    if expected_selection_sha256 is not None:
        expected_selection = _require_sha256(
            expected_selection_sha256,
            label="expected_selection_sha256",
        )
        if selection_sha256 != expected_selection:
            raise ValueError(
                f"feature selection {selection_sha256} != frozen protocol {expected_selection}"
            )
    phase2_generation_id = str(manifest.get("phase2_generation_id") or "")
    if len(phase2_generation_id) != 32:
        raise ValueError("feature manifest lacks a valid Phase 2 generation ID")
    phase2_manifest_sha256 = _require_sha256(
        manifest.get("phase2_manifest_sha256"),
        label="phase2_manifest_sha256",
    )
    if progress.get("phase2_generation_id") != phase2_generation_id:
        raise ValueError("feature progress Phase 2 generation mismatch")
    if progress.get("phase2_manifest_sha256") != phase2_manifest_sha256:
        raise ValueError("feature progress Phase 2 fingerprint mismatch")
    live_phase2_dir = (
        Path(phase2_frames_dir)
        if phase2_frames_dir is not None
        else Path(str(manifest.get("phase2_frames_dir") or ""))
    )
    live_phase2_manifest = live_phase2_dir / "manifest.json"
    if live_phase2_dir.exists() and not live_phase2_manifest.exists():
        raise FileNotFoundError(
            f"live Phase 2 directory exists without its manifest: {live_phase2_dir}"
        )
    if live_phase2_manifest.exists():
        live_manifest = _read_json(live_phase2_manifest)
        if live_manifest.get("phase2_generation_id") != phase2_generation_id:
            raise ValueError("feature extraction belongs to a stale Phase 2 generation")
        live_manifest_sha256 = _file_sha256(live_phase2_manifest)
        if live_manifest_sha256 != phase2_manifest_sha256:
            raise ValueError("live Phase 2 manifest fingerprint changed after feature extraction")
        if live_manifest.get("selection_sha256") != selection_sha256:
            raise ValueError("live Phase 2 selection differs from feature extraction")

    tokens = np.load(extraction_dir / "patch_tokens.npy", mmap_mode="r")
    expected_shape = tuple(int(x) for x in manifest["patch_tokens_shape"])
    if tuple(tokens.shape) != expected_shape or int(tokens.shape[0]) != count:
        raise ValueError(f"patch token shape {tokens.shape} != {expected_shape}")
    rows = np.unique(np.linspace(0, count - 1, min(sample_rows, count), dtype=np.int64))
    sample = np.asarray(tokens[rows], dtype=np.float32)
    if not np.isfinite(sample).all():
        raise ValueError("sampled patch tokens contain non-finite values")
    energy = np.square(sample).mean(axis=(1, 2, 3))
    if np.any(energy <= 1e-12):
        raise ValueError("sampled patch tokens contain zero-energy rows")
    scanned_rows = int(len(rows))
    if full_token_scan:
        scanned_rows = 0
        chunk_rows = 16
        for start in range(0, count, chunk_rows):
            end = min(start + chunk_rows, count)
            chunk = np.asarray(tokens[start:end], dtype=np.float32)
            if not np.isfinite(chunk).all():
                raise ValueError(f"patch tokens contain non-finite values in rows {start}:{end}")
            chunk_energy = np.square(chunk).mean(axis=(1, 2, 3))
            if np.any(chunk_energy <= 1e-12):
                raise ValueError(f"patch tokens contain zero-energy rows in {start}:{end}")
            scanned_rows += end - start

    for name in ("actions.npy", "uv_kps.npy", "valid_kp.npy", "rel_t.npy"):
        path = extraction_dir / name
        if not path.exists():
            raise FileNotFoundError(path)
        if path.is_symlink():
            raise ValueError(f"{name} is a deletion-unsafe symlink")

    wrist_shape = None
    if require_wrist_se3:
        progress = _read_json(extraction_dir / "wrist_se3_progress.json")
        if progress.get("status") != "completed" or int(progress.get("errors", -1)) != 0:
            raise ValueError("wrist SE(3) extraction is not clean and completed")
        if progress.get("selection_sha256") != selection_sha256:
            raise ValueError("wrist SE(3) selection hash mismatch")
        if progress.get("phase2_generation_id") != phase2_generation_id:
            raise ValueError("wrist SE(3) Phase 2 generation mismatch")
        if progress.get("phase2_manifest_sha256") != phase2_manifest_sha256:
            raise ValueError("wrist SE(3) Phase 2 fingerprint mismatch")
        wrist = np.load(extraction_dir / "actions_wrist_se3.npy", mmap_mode="r")
        wrist_shape = tuple(int(x) for x in wrist.shape)
        if wrist_shape != (count, int(manifest["steps"]), 18):
            raise ValueError(f"wrist SE(3) shape is {wrist_shape}")
        wrist_sample = np.asarray(wrist[rows], dtype=np.float32)
        if not np.isfinite(wrist_sample).all() or np.any(
            np.square(wrist_sample).mean(axis=(1, 2)) <= 1e-12
        ):
            raise ValueError("sampled wrist SE(3) rows are invalid")

    return {
        "status": "valid",
        "num_windows": count,
        "selection_sha256": selection_sha256,
        "phase2_generation_id": phase2_generation_id,
        "feature_augmentation": manifest.get("feature_augmentation"),
        "augmentation_seed": int(manifest.get("augmentation_seed", -1)),
        "sampled_rows": rows.tolist(),
        "sampled_energy_min": float(energy.min()),
        "token_rows_scanned": scanned_rows,
        "wrist_se3_shape": wrist_shape,
        "patch_tokens_stat": {
            "size": int((extraction_dir / "patch_tokens.npy").stat().st_size),
            "mtime_ns": int((extraction_dir / "patch_tokens.npy").stat().st_mtime_ns),
            "inode": int((extraction_dir / "patch_tokens.npy").stat().st_ino),
        },
    }
