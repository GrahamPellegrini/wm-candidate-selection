"""Shared world-model pre-extraction pipeline.

Two-phase DexWM extraction eliminates all data-loading overhead:

  Phase 2 ; dexwm_frames:
    MP4 decode + HDF5 → uint8 frames + annotations memmap.
    DINOv2 still runs at train time. Speedup: ~3-4x batch time.
    Storage: 2.4MB/window (10k=24GB, 100k=240GB).

  Phase 3 ; dexwm_features:
    Load Phase 2 frames → DINOv2 GPU pass → bfloat16 patch-token memmap.
    Training becomes CDiT-only (~1-2s/batch). Speedup: ~100x total.
    Storage: 8.3MB/window (10k=83GB, 100k=830GB).
    Requires frames extraction to exist first (or extract directly from MP4).

V-JEPA2:  Delegates to existing vjepa2_ac/extraction.py (already produces
          emb.npy memmap ; same infrastructure pattern).

Usage (Phase 2):
    config = WMExtractionConfig(model_type="dexwm_frames",
                                egodex_dir=..., output_dir=..., limit_windows=10_000)
    run_wm_extraction(config)

Usage (Phase 3, requires Phase 2 first):
    config = WMExtractionConfig(model_type="dexwm_features",
                                frames_dir=...,   # Phase 2 output
                                output_dir=...,
                                dexwm_repo_dir=upstream_root / "dexwm",
                                device="cuda", batch_size=32)
    run_wm_extraction(config)
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import cv2
import h5py
import numpy as np
from numpy.lib.format import open_memmap
from scipy.spatial.transform import Rotation as R

# ─── DexWM keypoint layout (mirrors EgoDexDataset 'all' key config) ──────────
_RIGHT_KEYS = [
    "rightHand",
    "rightThumbKnuckle",
    "rightThumbIntermediateBase",
    "rightThumbIntermediateTip",
    "rightThumbTip",
    "rightIndexFingerKnuckle",
    "rightIndexFingerIntermediateBase",
    "rightIndexFingerIntermediateTip",
    "rightIndexFingerTip",
    "rightMiddleFingerKnuckle",
    "rightMiddleFingerIntermediateBase",
    "rightMiddleFingerIntermediateTip",
    "rightMiddleFingerTip",
    "rightRingFingerKnuckle",
    "rightRingFingerIntermediateBase",
    "rightRingFingerIntermediateTip",
    "rightRingFingerTip",
    "rightLittleFingerKnuckle",
    "rightLittleFingerIntermediateBase",
    "rightLittleFingerIntermediateTip",
    "rightLittleFingerTip",
]
_LEFT_KEYS = [
    "leftHand",
    "leftThumbKnuckle",
    "leftThumbIntermediateBase",
    "leftThumbIntermediateTip",
    "leftThumbTip",
    "leftIndexFingerKnuckle",
    "leftIndexFingerIntermediateBase",
    "leftIndexFingerIntermediateTip",
    "leftIndexFingerTip",
    "leftMiddleFingerKnuckle",
    "leftMiddleFingerIntermediateBase",
    "leftMiddleFingerIntermediateTip",
    "leftMiddleFingerTip",
    "leftRingFingerKnuckle",
    "leftRingFingerIntermediateBase",
    "leftRingFingerIntermediateTip",
    "leftRingFingerTip",
    "leftLittleFingerKnuckle",
    "leftLittleFingerIntermediateBase",
    "leftLittleFingerIntermediateTip",
    "leftLittleFingerTip",
]
_ALL_KEYS = _LEFT_KEYS + _RIGHT_KEYS  # 42 keypoints
# Indices into ALL_KEYS for hand tips used in heatmaps (6 per hand)
_TIP_IDX_LEFT = [0, 4, 8, 12, 16, 20]
_TIP_IDX_RIGHT = [0, 4, 8, 12, 16, 20]
_HAND_TIP_KEYS = [_LEFT_KEYS[i] for i in _TIP_IDX_LEFT] + [
    _RIGHT_KEYS[i] for i in _TIP_IDX_RIGHT
]  # 12 keypoints
_POSE_COUNT = len(_ALL_KEYS) + 2  # 42 hand joints + camera position + camera rotation
_ACTION_POSE_COUNT = _POSE_COUNT * 2  # concat(curr_poses, next_poses), as upstream DexWM expects

# DexWM intrinsic matrix (EgoDex camera, hardcoded in upstream)
_INTRINSIC = np.array(
    [[736.6339, 0.0, 960.0], [0.0, 736.6339, 540.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
_PATCH_SIZE = 14
_IMG_HEIGHT = 224
_IMG_WIDTH_ASPECT = int(_IMG_HEIGHT * 1920 / 1080)  # = 398 (approx)
_IMG_WIDTH = 392  # after patch-aligned centre crop (closest multiple of 14 ≤ 398)
_CROP_OFFSET = 3  # pixels to drop from each side: (398 - 392) / 2 = 3


@dataclass(frozen=True)
class WMExtractionConfig:
    """Shared config for world-model pre-extraction.

    model_type controls which extraction path runs:
      "dexwm_frames"   ; Phase 2: raw frames + annotations to uint8 memmap
      "dexwm_features" ; Phase 3: DINOv2 patch tokens to bfloat16 memmap
                         (reads from a Phase 2 frames_dir)
      "vjepa2_ac" / "vjepa2_no_ac" ; delegates to existing vjepa2 pipeline

    Backward compat: model_type="dexwm" is an alias for "dexwm_frames".
    """

    model_type: Literal["dexwm", "dexwm_frames", "dexwm_features", "vjepa2_ac", "vjepa2_no_ac"]
    output_dir: Path
    # Phase 2 (dexwm_frames) ; raw data source
    egodex_dir: Path | None = None  # user-selected raw split directory
    egodex_dirs: Sequence[Path] | None = None  # cumulative scopes, e.g. parts 1+2+3
    num_context: int = 8
    max_context_len: int = 120
    image_size: int = 224
    # Phase 3 (dexwm_features) ; reads from Phase 2
    frames_dir: Path | None = None  # Phase 2 output_dir
    dexwm_repo_dir: Path | None = None  # upstream DexWM repo (for DINOv2 model)
    device: str = "cuda"
    # V-JEPA2
    windows_pkl: Path | None = None
    # Shared
    batch_size: int = 64
    limit_windows: int | None = None
    selection_seed: int = 42
    temporal_seed: int = 0
    augmentation_seed: int = 0
    feature_augmentation: Literal["native_seeded", "none"] = "native_seeded"
    expected_selection_sha256: str | None = None
    force: bool = False


def run_wm_extraction(config: WMExtractionConfig) -> Path:
    """Shared entry point. Dispatches to model-specific extraction."""
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mt = config.model_type
    if mt in ("dexwm", "dexwm_frames"):
        return _extract_dexwm(config, output_dir)
    elif mt == "dexwm_features":
        return _extract_dexwm_features(config, output_dir)
    elif mt in ("vjepa2_ac", "vjepa2_no_ac"):
        return _extract_vjepa2(config, output_dir)
    else:
        raise ValueError(f"Unknown model_type: {mt!r}")


# ─── DexWM extraction ─────────────────────────────────────────────────────────


def _stable_seed(seed: int, namespace: str, value: str) -> int:
    payload = f"{int(seed)}\0{namespace}\0{value}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**32)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sha256(value: str, *, label: str) -> str:
    normalized = str(value).strip().lower()
    if len(normalized) != 64 or any(ch not in "0123456789abcdef" for ch in normalized):
        raise ValueError(f"{label} must be a 64-character lowercase SHA-256")
    return normalized


def _unlink_fresh_memmap_payloads(paths: Sequence[Path]) -> None:
    """Break any hardlinks before fresh memmaps truncate their destination names."""
    for path in paths:
        if path.exists() or path.is_symlink():
            path.unlink()


def _python_tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*.py") if path.is_file())
    if not files:
        raise FileNotFoundError(f"No Python files found under {root}")
    for path in files:
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _window_selection(
    raw_roots: Sequence[Path],
    *,
    limit_windows: int | None,
    selection_seed: int,
    temporal_seed: int,
) -> tuple[list[dict[str, object]], int, str, dict[str, int]]:
    """Select a seeded, no-replacement window set from the complete scope."""
    candidates: list[dict[str, object]] = []
    frame_range = (np.arange(1, 11) / 10).tolist()
    for root in raw_roots:
        source_part = root.name
        for clip in sorted(root.rglob("*.mp4")):
            if clip.stat().st_size <= 0:
                continue
            try:
                rel_clip = str(clip.relative_to(root))
            except ValueError:
                rel_clip = clip.name
            for frame_seg in frame_range:
                window_id = f"{source_part}/{rel_clip}#segment={float(frame_seg):.1f}"
                candidates.append(
                    {
                        "clip_file": str(clip),
                        "frame_seg": float(frame_seg),
                        "source_root": str(root),
                        "source_part": source_part,
                        "window_id": window_id,
                        "temporal_seed": _stable_seed(temporal_seed, "dexwm-temporal", window_id),
                    }
                )
    if not candidates:
        raise RuntimeError(f"No .mp4 files found in DexWM raw roots: {[str(p) for p in raw_roots]}")

    requested = len(candidates) if limit_windows is None else int(limit_windows)
    if requested <= 0:
        raise ValueError("limit_windows must be positive when provided")
    if requested > len(candidates):
        raise ValueError(
            f"Requested {requested} DexWM windows, but scope contains only {len(candidates)}"
        )
    permutation = np.random.default_rng(int(selection_seed)).permutation(len(candidates))
    selected = [candidates[int(idx)] for idx in permutation[:requested]]
    canonical = ("\n".join(str(row["window_id"]) for row in selected) + "\n").encode("utf-8")
    selection_sha256 = hashlib.sha256(canonical).hexdigest()
    source_counts: dict[str, int] = {}
    for row in selected:
        source = str(row["source_part"])
        source_counts[source] = source_counts.get(source, 0) + 1
    return selected, len(candidates), selection_sha256, source_counts


def _sample_dexwm_frame_indices(
    *,
    total_frames: int,
    frame_seg: float,
    num_context: int,
    max_context_len: int,
    seed: int,
) -> np.ndarray:
    """Reproduce upstream random endpoint + variable-time sampling deterministically."""
    if int(total_frames) <= 0:
        raise ValueError(f"total_frames must be positive, got {total_frames}")
    frame_skip = max_context_len // num_context
    np_rng = np.random.default_rng(int(seed))
    py_rng = random.Random(int(seed))

    if total_frames > max_context_len:
        frame_id_max = int(max_context_len + frame_seg * (total_frames - max_context_len)) - 1
        frame_id_min = frame_id_max - max_context_len
        if frame_id_max <= frame_id_min:
            raise ValueError(f"Invalid DexWM endpoint range [{frame_id_min}, {frame_id_max})")
        frame_id = int(np_rng.integers(low=frame_id_min, high=frame_id_max))
        context_span = max_context_len
    else:
        context_span = (total_frames - 1) // frame_skip * frame_skip
        frame_id = context_span

    pool = list(range(frame_id - context_span, frame_id))
    indices = py_rng.sample(pool, min(num_context, len(pool))) if pool else [0]
    indices = sorted(indices)
    if len(indices) < num_context:
        indices = [indices[0]] * (num_context - len(indices)) + indices
    indices.append(frame_id)
    return np.clip(np.asarray(sorted(indices), dtype=np.int32), 0, total_frames - 1)


def _extract_dexwm(config: WMExtractionConfig, output_dir: Path) -> Path:
    raw_roots = [Path(p) for p in (config.egodex_dirs or [])]
    if config.egodex_dir is not None:
        raw_roots.append(Path(config.egodex_dir))
    raw_roots = list(dict.fromkeys(raw_roots))
    if not raw_roots:
        raise ValueError("egodex_dir or egodex_dirs is required for model_type='dexwm'")

    progress_path = output_dir / "progress.json"
    manifest_path = output_dir / "manifest.json"

    # Build full index: (clip_file, frame_segment)
    missing_roots = [str(root) for root in raw_roots if not root.exists()]
    if missing_roots:
        raise FileNotFoundError(f"DexWM raw roots not found: {missing_roots}")
    index, candidate_windows, selection_sha256, source_part_counts = _window_selection(
        raw_roots,
        limit_windows=config.limit_windows,
        selection_seed=config.selection_seed,
        temporal_seed=config.temporal_seed,
    )
    if config.expected_selection_sha256 is not None:
        expected_selection = _require_sha256(
            config.expected_selection_sha256,
            label="expected_selection_sha256",
        )
        if selection_sha256 != expected_selection:
            raise ValueError(
                "DexWM Phase 2 selection does not match the frozen protocol: "
                f"{selection_sha256} != {expected_selection}"
            )
    if config.force and manifest_path.exists():
        manifest_path.unlink()

    N = len(index)
    T = config.num_context + 1  # total frames per window (context + goal)
    steps = T - 1  # num transitions per window

    # Resume or extend existing extraction
    num_done = 0
    frames_path = output_dir / "frames.npy"
    frame_counts_path = output_dir / "frame_counts.jsonl"
    phase2_generation_id = uuid.uuid4().hex
    if not config.force and progress_path.exists():
        try:
            prog = json.loads(progress_path.read_text())
            phase2_generation_id = str(prog.get("phase2_generation_id") or "")
            if len(phase2_generation_id) != 32:
                raise ValueError("progress lacks a valid phase2_generation_id")
            recorded_selection = prog.get("selection_sha256")
            if recorded_selection != selection_sha256:
                raise ValueError(
                    f"selection hash changed: {recorded_selection} != {selection_sha256}"
                )
            existing_total = int(prog.get("total", 0))
            num_done = int(prog.get("num_done", 0))
            if existing_total == N:
                if num_done >= N:
                    required = (
                        "frames.npy",
                        "actions.npy",
                        "uv_kps.npy",
                        "valid_kp.npy",
                        "rel_t.npy",
                        "index.jsonl",
                        "manifest.json",
                    )
                    missing = [name for name in required if not (output_dir / name).exists()]
                    if missing:
                        raise FileNotFoundError(
                            f"completed Phase 2 progress has missing payloads: {missing}"
                        )
                    print(
                        f"[dexwm extract] Already complete ({N} windows). Use force=True to redo."
                    )
                    return output_dir
                print(f"[dexwm extract] Resuming from {num_done}/{N}")
            elif 0 < existing_total < N:
                # Smaller extraction exists ; extend in-place without re-extracting
                print(f"[dexwm extract] Extending existing {existing_total}→{N} windows in-place")
                _extend_phase2_inplace(output_dir, existing_total, N, T, steps)
                # Append new index entries for the added rows
                index_path_tmp = output_dir / "index.jsonl"
                with index_path_tmp.open("a") as fh:
                    for row in range(existing_total, N):
                        fh.write(json.dumps({"row": row, **index[row]}) + "\n")
                num_done = existing_total  # resume from the old endpoint
                _write_progress(
                    progress_path,
                    num_done,
                    N,
                    int(prog.get("errors", 0)),
                    status="running",
                    selection_sha256=selection_sha256,
                    phase2_generation_id=phase2_generation_id,
                )
        except Exception as exc:
            raise RuntimeError(
                f"Refusing unsafe Phase 2 resume from {output_dir}: {exc}. "
                "Use a new output directory or --force after preserving provenance."
            ) from exc

    # Allocate / open memmaps
    actions_path = output_dir / "actions.npy"
    uv_kps_path = output_dir / "uv_kps.npy"
    valid_kp_path = output_dir / "valid_kp.npy"
    rel_t_path = output_dir / "rel_t.npy"

    if not config.force and frames_path.exists() and not progress_path.exists():
        raise RuntimeError(
            f"Refusing Phase 2 reuse because payloads exist without progress: {output_dir}"
        )
    mode = "r+" if (not config.force and frames_path.exists()) else "w+"
    payload_paths = (frames_path, actions_path, uv_kps_path, valid_kp_path, rel_t_path)
    if mode == "w+":
        # open_memmap(mode="w+") truncates an existing inode. Phase 3 may hold
        # hardlinks to annotation payloads, so remove names first to guarantee
        # that a fresh extraction receives fresh inodes.
        _unlink_fresh_memmap_payloads(payload_paths)
        if frame_counts_path.exists():
            frame_counts_path.unlink()
    frames_mm = open_memmap(
        frames_path, mode=mode, dtype=np.uint8, shape=(N, T, _IMG_HEIGHT, _IMG_WIDTH, 3)
    )
    actions_mm = open_memmap(
        actions_path, mode=mode, dtype=np.float32, shape=(N, steps, _ACTION_POSE_COUNT, 3)
    )
    uv_kps_mm = open_memmap(
        uv_kps_path, mode=mode, dtype=np.float32, shape=(N, steps, len(_HAND_TIP_KEYS), 2)
    )
    valid_kp_mm = open_memmap(
        valid_kp_path, mode=mode, dtype=np.float32, shape=(N, steps, len(_HAND_TIP_KEYS))
    )
    rel_t_mm = open_memmap(rel_t_path, mode=mode, dtype=np.int32, shape=(N, steps))

    # Write index file (mapping row → clip/frame_seg)
    index_path = output_dir / "index.jsonl"
    if config.force or not index_path.exists():
        with index_path.open("w") as fh:
            for row, entry in enumerate(index):
                fh.write(json.dumps({"row": row, **entry}) + "\n")

    recorded_frame_counts: dict[int, int] = {}
    if mode == "r+":
        if not frame_counts_path.exists():
            raise RuntimeError(
                f"Cannot safely resume Phase 2 without frame-count journal: {frame_counts_path}"
            )
        for line in frame_counts_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            recorded_frame_counts[int(payload["row"])] = int(payload["total_frames"])
        missing_counts = [row for row in range(num_done) if row not in recorded_frame_counts]
        if missing_counts:
            raise RuntimeError(
                f"Phase 2 frame-count journal is missing completed rows, first={missing_counts[0]}"
            )
    frame_counts_handle = frame_counts_path.open("a", encoding="utf-8", buffering=1)

    started_at = time.perf_counter()
    errors = 0

    for row in range(num_done, N):
        entry = index[row]
        frame_seg = float(entry["frame_seg"])
        clip_file = str(entry["clip_file"])

        try:
            result = _extract_dexwm_window(
                clip_file=clip_file,
                frame_seg=frame_seg,
                num_context=config.num_context,
                max_context_len=config.max_context_len,
                image_size=config.image_size,
                temporal_seed=int(entry["temporal_seed"]),
            )
            if not np.isfinite(result["actions"]).all():
                raise ValueError("non-finite action annotations")
            if not np.isfinite(result["uv_kps"]).all():
                raise ValueError("non-finite projected keypoints")
            if not np.isfinite(result["valid_kp"]).all():
                raise ValueError("non-finite keypoint-validity mask")
            if float(np.square(result["frames"].astype(np.float32)).mean()) <= 1e-12:
                raise ValueError("zero-energy video window")
        except Exception as exc:
            errors += 1
            frames_mm.flush()
            actions_mm.flush()
            uv_kps_mm.flush()
            valid_kp_mm.flush()
            rel_t_mm.flush()
            _write_progress(
                progress_path,
                row,
                N,
                errors,
                status="failed",
                failed_row=row,
                failed_window_id=str(entry["window_id"]),
                selection_sha256=selection_sha256,
                phase2_generation_id=phase2_generation_id,
            )
            frame_counts_handle.close()
            raise RuntimeError(
                f"DexWM Phase 2 failed closed at row {row}, window_id={entry['window_id']}: {exc}"
            ) from exc

        frames_mm[row] = result["frames"]
        actions_mm[row] = result["actions"]
        uv_kps_mm[row] = result["uv_kps"]
        valid_kp_mm[row] = result["valid_kp"]
        rel_t_mm[row] = result["rel_t"]
        total_frames = int(result["total_frames"])
        recorded_frame_counts[row] = total_frames
        frame_counts_handle.write(json.dumps({"row": row, "total_frames": total_frames}) + "\n")

        if (row + 1) % config.batch_size == 0 or row + 1 == N:
            frames_mm.flush()
            actions_mm.flush()
            uv_kps_mm.flush()
            valid_kp_mm.flush()
            rel_t_mm.flush()
            elapsed = max(1e-6, time.perf_counter() - started_at)
            done_this_run = (row + 1) - num_done
            wps = done_this_run / elapsed
            eta = (N - row - 1) / wps if wps > 0 else -1
            eta_str = f"{eta / 60:.1f}m" if eta >= 0 else "n/a"
            pct = 100.0 * (row + 1) / N
            print(
                f"  [{row + 1}/{N} ({pct:.1f}%)] {wps:.1f} win/s | eta={eta_str} | errors={errors}",
                flush=True,
            )
            _write_progress(
                progress_path,
                row + 1,
                N,
                errors,
                status="running",
                selection_sha256=selection_sha256,
                phase2_generation_id=phase2_generation_id,
            )

    frame_counts_handle.close()
    if len(recorded_frame_counts) != N:
        raise RuntimeError(
            f"Phase 2 frame-count journal has {len(recorded_frame_counts)} rows, expected {N}"
        )
    index_tmp = index_path.with_suffix(".jsonl.tmp")
    with index_tmp.open("w", encoding="utf-8") as fh:
        for row, entry in enumerate(index):
            fh.write(
                json.dumps(
                    {
                        "row": row,
                        **entry,
                        "total_frames": int(recorded_frame_counts[row]),
                    }
                )
                + "\n"
            )
    index_tmp.replace(index_path)

    elapsed_total = time.perf_counter() - started_at
    manifest = {
        "schema_version": "wm_candidate_selection.dexwm_extraction_v2.v1",
        "model_type": "dexwm",
        "egodex_dir": str(raw_roots[0]),
        "egodex_dirs": [str(root) for root in raw_roots],
        "num_clips": candidate_windows // 10,
        "status": "completed",
        "candidate_windows": candidate_windows,
        "num_windows": N,
        "selection_strategy": "seeded_permutation_without_replacement",
        "selection_seed": int(config.selection_seed),
        "temporal_sampling": "upstream_random_endpoint_variable_context_seeded_per_window",
        "temporal_seed": int(config.temporal_seed),
        "selection_sha256": selection_sha256,
        "phase2_generation_id": phase2_generation_id,
        "source_part_counts": source_part_counts,
        "T": T,
        "steps": steps,
        "num_context": config.num_context,
        "max_context_len": config.max_context_len,
        "image_size": config.image_size,
        "img_height": _IMG_HEIGHT,
        "img_width": _IMG_WIDTH,
        "num_all_keys": len(_ALL_KEYS),
        "pose_count": _POSE_COUNT,
        "action_pose_count": _ACTION_POSE_COUNT,
        "num_hand_tip_keys": len(_HAND_TIP_KEYS),
        "frames_shape": list(frames_mm.shape),
        "actions_shape": list(actions_mm.shape),
        "uv_kps_shape": list(uv_kps_mm.shape),
        "errors": errors,
        "elapsed_seconds": float(elapsed_total),
        "windows_per_sec": float(N / max(elapsed_total, 1e-6)),
        "output_dir": str(output_dir),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    _write_progress(
        progress_path,
        N,
        N,
        errors,
        status="completed",
        selection_sha256=selection_sha256,
        phase2_generation_id=phase2_generation_id,
    )
    print(
        f"[dexwm extract] done ; {N} windows in {elapsed_total:.1f}s "
        f"({manifest['windows_per_sec']:.1f} win/s, {errors} errors)"
    )
    return output_dir


def _extract_dexwm_window(
    *,
    clip_file: str,
    frame_seg: float,
    num_context: int,
    max_context_len: int,
    image_size: int,
    temporal_seed: int,
) -> dict:
    """Extract one (clip, frame_seg) window.

    Returns dict with keys: frames, actions, uv_kps, valid_kp, rel_t, total_frames
    Mirrors EgoDexDataset.__getitem__ with var_time=False for determinism.
    """
    annotation_file = clip_file.replace(".mp4", ".hdf5")
    # Determine frame count from video
    cap = cv2.VideoCapture(clip_file)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {clip_file}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if total_frames <= 0:
        raise ValueError(f"Video reports invalid frame count {total_frames}: {clip_file}")

    indices = _sample_dexwm_frame_indices(
        total_frames=total_frames,
        frame_seg=frame_seg,
        num_context=num_context,
        max_context_len=max_context_len,
        seed=temporal_seed,
    )
    T = num_context + 1
    rel_t = (indices[1:] - indices[:-1]).astype(np.int32)

    # Decode frames using OpenCV
    cap = cv2.VideoCapture(clip_file)
    frames_out = np.zeros((T, _IMG_HEIGHT, _IMG_WIDTH, 3), dtype=np.uint8)
    unique_sorted = sorted(set(indices.tolist()))
    decoded: dict[int, np.ndarray] = {}
    prev_pos = -1
    for idx in unique_sorted:
        if idx != prev_pos + 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = _dexwm_image_transform(frame, image_size)
        else:
            cap.release()
            raise RuntimeError(f"Failed to decode frame {idx} from {clip_file}")
        decoded[idx] = frame
        prev_pos = idx
    cap.release()

    for t, idx in enumerate(indices.tolist()):
        frames_out[t] = decoded[idx]

    # Read HDF5 annotations
    with h5py.File(annotation_file, "r") as ann:
        required_streams = [*_ALL_KEYS, "camera"]
        mismatched_streams = {
            key: int(ann["transforms"][key].shape[0])
            for key in required_streams
            if int(ann["transforms"][key].shape[0]) != total_frames
        }
        if mismatched_streams:
            raise ValueError(
                f"video/HDF5 frame-count mismatch for {clip_file}: "
                f"video={total_frames}, transforms={mismatched_streams}"
            )
        steps = T - 1
        actions_out = np.zeros((steps, _ACTION_POSE_COUNT, 3), dtype=np.float32)
        uv_kps_out = np.zeros((steps, len(_HAND_TIP_KEYS), 2), dtype=np.float32)
        valid_kp_out = np.zeros((steps, len(_HAND_TIP_KEYS)), dtype=np.float32)

        for step in range(steps):
            curr_idx = int(indices[step])
            next_idx = int(indices[step + 1])

            cam_mat = np.array(ann["transforms"]["camera"][curr_idx], dtype=np.float64)
            cam_ext = np.linalg.inv(cam_mat)  # world → camera

            # Poses in camera frame for current frame (same reference for all steps as in upstream)
            if step == 0:
                ref_cam_ext = cam_ext

            curr_poses = _read_poses(ann, curr_idx, ref_cam_ext)
            next_poses = _read_poses(ann, next_idx, ref_cam_ext)

            # actions: concat(curr_poses, next_poses); prepare_actions() halves this
            # to form next-current deltas with 44*3 = 132 conditioning dimensions.
            actions_out[step] = np.concatenate([curr_poses, next_poses], axis=0)

            # UV keypoints for heatmap reconstruction (goal frame, ref camera)
            cam_curr_mat = np.array(ann["transforms"]["camera"][next_idx], dtype=np.float64)
            cam_curr_ext = np.linalg.inv(cam_curr_mat)
            for k, key in enumerate(_HAND_TIP_KEYS):
                pos = np.array(ann["transforms"][key][next_idx], dtype=np.float64)[:3, 3]
                pos_hom = np.append(pos, 1.0)
                u, v = _project_kp(pos_hom[:3], cam_curr_ext)
                uv_kps_out[step, k] = [u, v]
                # Valid if within image bounds
                valid_kp_out[step, k] = float(0 < u < _IMG_WIDTH and 0 < v < _IMG_HEIGHT)

    return {
        "frames": frames_out,  # (T, H, W, 3) uint8
        "actions": actions_out,  # (steps, num_kp+2, 3) float32
        "uv_kps": uv_kps_out,  # (steps, 12, 2) float32
        "valid_kp": valid_kp_out,  # (steps, 12) float32
        "rel_t": rel_t,  # (steps,) int32
        "total_frames": total_frames,
    }


def _read_poses(ann: h5py.File, frame_idx: int, cam_ext: np.ndarray) -> np.ndarray:
    """Read all keypoint + camera poses in cam_ext's reference frame."""
    poses = []
    for key in _ALL_KEYS:
        pos = np.array(ann["transforms"][key][frame_idx], dtype=np.float64)[:3, 3]
        pos_hom = np.append(pos, 1.0)[:, None]
        pos_cam = cam_ext @ pos_hom
        poses.append(pos_cam[:3, 0])

    # Camera position and rotation in world frame
    cam_world = np.array(ann["transforms"]["camera"][frame_idx], dtype=np.float64)
    cam_pos = cam_world[:3, 3]
    cam_rot = R.from_matrix(cam_world[:3, :3]).as_euler("xyz")
    poses.append(cam_pos)
    poses.append(cam_rot)
    return np.array(poses, dtype=np.float32)  # (num_kp+2, 3)


def _project_kp(pos_world: np.ndarray, cam_curr_ext: np.ndarray) -> tuple[float, float]:
    """Project 3D world point to (u, v) in DexWM's resized+cropped image space."""
    pos_hom = np.append(pos_world, 1.0)
    cam_point = cam_curr_ext @ pos_hom
    pixel = _INTRINSIC @ cam_point[:3]
    u_raw = pixel[0] / pixel[2]
    v_raw = pixel[1] / pixel[2]
    # Map from raw 1920×1080 space to resized 224×398, then crop 3px each side
    u = u_raw / 1920.0 * (_IMG_WIDTH + 2 * _CROP_OFFSET) - _CROP_OFFSET
    v = v_raw / 1080.0 * _IMG_HEIGHT
    return float(u), float(v)


def _dexwm_image_transform(frame_rgb: np.ndarray, image_size: int) -> np.ndarray:
    """Resize 1920×1080 BGR frame to DexWM's (224, 392, 3) uint8 in RGB."""
    h, w = frame_rgb.shape[:2]
    ar = w / h
    new_w = int(image_size * ar)
    resized = cv2.resize(frame_rgb, (new_w, image_size), interpolation=cv2.INTER_LINEAR)
    # Centre-crop to closest multiple of patch_size=14 below new_w
    if resized.shape[1] > _IMG_WIDTH:
        trim = (resized.shape[1] - _IMG_WIDTH) // 2
        resized = resized[:, trim : trim + _IMG_WIDTH]
    return resized.astype(np.uint8)


def _write_progress(
    path: Path,
    num_done: int,
    total: int,
    errors: int,
    **extra: object,
) -> None:
    payload: dict[str, object] = {
        "num_done": num_done,
        "total": total,
        "errors": errors,
        "pct": round(100.0 * num_done / max(1, total), 2),
    }
    payload.update(extra)
    path.write_text(json.dumps(payload, indent=2))


def _extend_npy_inplace(path: Path, new_N: int) -> int:
    """Extend a .npy file's first dimension to new_N rows without copying data.

    Rewrites the shape in the numpy header in-place, then uses os.truncate to
    grow the file with sparse zeros (no data is copied; the OS allocates new
    blocks lazily on first write). Returns old_N.

    Works for C-contiguous v1.0 / v2.0 .npy files where the new shape string
    fits in the same padded header block as the old one (true for all practical
    window counts up to 9,999,999).
    """
    import struct

    with path.open("r+b") as fh:
        magic = fh.read(6)
        if magic[:6] != b"\x93NUMPY":
            raise ValueError(f"Not a .npy file: {path}")
        ver_major = fh.read(1)[0]
        _ver_minor = fh.read(1)[0]
        if ver_major == 1:
            (header_len,) = struct.unpack("<H", fh.read(2))
            prefix_sz = 10
        elif ver_major == 2:
            (header_len,) = struct.unpack("<I", fh.read(4))
            prefix_sz = 12
        else:
            raise ValueError(f"Unsupported .npy version {ver_major}")

        data_offset = prefix_sz + header_len
        raw_header = fh.read(header_len)

    # Parse the header dict via string replace (avoids ast.literal_eval quoting quirks)
    header_str = raw_header.decode("latin1")
    import ast as _ast

    header_dict = _ast.literal_eval(header_str.strip())
    old_shape = tuple(header_dict["shape"])
    old_N = old_shape[0]
    if old_N >= new_N:
        return old_N

    dtype = np.dtype(header_dict["descr"])
    row_bytes = int(np.prod(old_shape[1:])) * dtype.itemsize
    new_file_size = data_offset + new_N * row_bytes

    # Rewrite header in-place: replace old shape string with new, adjust padding
    new_shape = (new_N,) + old_shape[1:]
    old_shape_str = str(old_shape)
    new_shape_str = str(new_shape)
    new_header_str = header_str.replace(old_shape_str, new_shape_str, 1)
    delta = len(new_shape_str) - len(old_shape_str)
    if delta != 0:
        body = new_header_str[:-1].rstrip(" ")  # strip trailing spaces before \n
        new_header_str = body.ljust(len(header_str) - 1) + "\n"
    if len(new_header_str) != len(header_str):
        raise ValueError(
            f"Header size changed ({len(header_str)}→{len(new_header_str)}) when "
            f"extending {path.name} from {old_N}→{new_N}. Cannot extend in-place."
        )

    with path.open("r+b") as fh:
        fh.seek(prefix_sz)
        fh.write(new_header_str.encode("latin1"))

    # Grow file on disk with sparse zeros (no copy, no actual I/O for new rows)
    if new_file_size > path.stat().st_size:
        os.truncate(path, new_file_size)

    return old_N


def _extend_phase2_inplace(output_dir: Path, old_N: int, new_N: int, T: int, steps: int) -> None:
    """Extend all Phase 2 memmaps from old_N to new_N rows in-place."""
    specs = [
        ("frames.npy", np.uint8, (T, _IMG_HEIGHT, _IMG_WIDTH, 3)),
        ("actions.npy", np.float32, (steps, _ACTION_POSE_COUNT, 3)),
        ("uv_kps.npy", np.float32, (steps, len(_HAND_TIP_KEYS), 2)),
        ("valid_kp.npy", np.float32, (steps, len(_HAND_TIP_KEYS))),
        ("rel_t.npy", np.int32, (steps,)),
    ]
    for fname, _dtype, _row_shape in specs:
        p = output_dir / fname
        if p.exists():
            _extend_npy_inplace(p, new_N)
            print(f"[dexwm extract] extended {fname}: {old_N}→{new_N} rows")


def _extend_phase3_inplace(output_dir: Path, old_N: int, new_N: int) -> None:
    """Extend the Phase 3 patch_tokens memmap from old_N to new_N rows in-place."""
    p = output_dir / "patch_tokens.npy"
    if p.exists():
        _extend_npy_inplace(p, new_N)
        print(f"[dexwm features] extended patch_tokens.npy: {old_N}→{new_N} rows")


def _materialize_annotation_file(src: Path, dst: Path) -> str:
    """Create a deletion-safe shared annotation payload."""
    if dst.exists():
        return "existing"
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def _native_seeded_preprocess(
    frames_batch: np.ndarray,
    *,
    row_ids: Sequence[str],
    augmentation_seed: int,
    mode: Literal["native_seeded", "none"],
    device: object,
):
    """Apply the upstream DexWM video augmentation once per one-pass sample."""
    import torch
    import torchvision.transforms.v2 as transforms
    from torchvision import tv_tensors

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    augmentation = transforms.Compose(
        [
            transforms.RandomApply(
                [transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)],
                p=0.5,
            ),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3)],
                p=0.5,
            ),
            normalize,
        ]
    )
    processed = []
    cuda_devices = []
    if getattr(device, "type", None) == "cuda":
        cuda_devices = [
            int(device.index)
            if getattr(device, "index", None) is not None
            else torch.cuda.current_device()
        ]
    for local_idx, row_id in enumerate(row_ids):
        video = torch.from_numpy(np.array(frames_batch[local_idx], copy=True))
        video = video.to(device, non_blocking=True).float().permute(0, 3, 1, 2) / 255.0
        video = tv_tensors.Video(video)
        if mode == "native_seeded":
            row_seed = _stable_seed(augmentation_seed, "dexwm-augmentation", row_id)
            with torch.random.fork_rng(devices=cuda_devices):
                torch.manual_seed(int(row_seed))
                if cuda_devices:
                    torch.cuda.manual_seed_all(int(row_seed))
                video = augmentation(video)
        elif mode == "none":
            video = normalize(video)
        else:
            raise ValueError(f"Unsupported feature_augmentation mode: {mode}")
        processed.append(torch.as_tensor(video))
    return torch.stack(processed, dim=0)


# ─── Phase 3: DINOv2 patch-token extraction ───────────────────────────────────


def _extract_dexwm_features(config: WMExtractionConfig, output_dir: Path) -> Path:
    """Extract DINOv2 patch tokens from Phase 2 frames → bfloat16 memmap.

    After this, training only needs the CDiT transformer (~1-2s/batch vs 28s).
    Requires a completed Phase 2 frames extraction in config.frames_dir.

    Output: patch_tokens.npy  float16 (N, T, 448, 1024)
            actions.npy       float32 (N, steps, kp+2, 3)   [copied from Phase 2]
            uv_kps.npy        float32 (N, steps, 12, 2)
            valid_kp.npy      float32 (N, steps, 12)
            rel_t.npy         int32   (N, steps)
            manifest.json
    """
    import sys

    import torch

    if config.frames_dir is None:
        raise ValueError("frames_dir (Phase 2 output) is required for model_type='dexwm_features'")
    if config.dexwm_repo_dir is None:
        raise ValueError("dexwm_repo_dir is required for model_type='dexwm_features'")

    frames_dir = Path(config.frames_dir)
    p2_manifest_path = frames_dir / "manifest.json"
    if not p2_manifest_path.exists():
        raise FileNotFoundError(
            f"Phase 2 manifest not found: {p2_manifest_path}. "
            "Run Phase 2 (dexwm_frames) extraction first."
        )
    p2 = json.loads(p2_manifest_path.read_text())
    if p2.get("status") != "completed" or int(p2.get("errors", -1)) != 0:
        raise ValueError(
            f"Phase 2 manifest is not a clean completed extraction: {p2_manifest_path}"
        )
    selection_sha256 = str(p2.get("selection_sha256") or "")
    if len(selection_sha256) != 64:
        raise ValueError(f"Phase 2 manifest lacks a valid selection_sha256: {p2_manifest_path}")
    if config.expected_selection_sha256 is not None:
        expected_selection = _require_sha256(
            config.expected_selection_sha256,
            label="expected_selection_sha256",
        )
        if selection_sha256 != expected_selection:
            raise ValueError(
                "DexWM Phase 3 selection does not match the frozen protocol: "
                f"{selection_sha256} != {expected_selection}"
            )
    phase2_generation_id = str(p2.get("phase2_generation_id") or "")
    if len(phase2_generation_id) != 32:
        raise ValueError(f"Phase 2 manifest lacks a valid generation ID: {p2_manifest_path}")
    phase2_manifest_sha256 = _file_sha256(p2_manifest_path)
    N = int(p2["num_windows"])
    T = int(p2["T"])
    steps = int(p2["steps"])

    if config.limit_windows is not None:
        N = min(N, int(config.limit_windows))

    progress_path = output_dir / "progress.json"
    manifest_path = output_dir / "manifest.json"
    if config.force and manifest_path.exists():
        manifest_path.unlink()
    index_path = frames_dir / "index.jsonl"
    if not index_path.exists():
        raise FileNotFoundError(f"Phase 2 index missing: {index_path}")
    index_rows = [
        json.loads(line)
        for line in index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(index_rows) < N:
        raise ValueError(f"Phase 2 index has {len(index_rows)} rows but extraction requires {N}")
    row_ids = [str(row["window_id"]) for row in index_rows[:N]]

    # Resume or extend existing feature extraction
    num_done = 0
    tokens_path = output_dir / "patch_tokens.npy"
    if not config.force and progress_path.exists():
        try:
            prog = json.loads(progress_path.read_text())
            if prog.get("selection_sha256") != selection_sha256:
                raise ValueError("Phase 3 selection hash does not match Phase 2")
            if prog.get("phase2_generation_id") != phase2_generation_id:
                raise ValueError("Phase 3 resume belongs to a different Phase 2 generation")
            if prog.get("phase2_manifest_sha256") != phase2_manifest_sha256:
                raise ValueError("Phase 2 manifest changed since Phase 3 began")
            if prog.get("feature_augmentation") != config.feature_augmentation:
                raise ValueError("Phase 3 augmentation mode changed across resume")
            if prog.get("augmentation_seed") != int(config.augmentation_seed):
                raise ValueError("Phase 3 augmentation seed changed across resume")
            existing_total = int(prog.get("total", 0))
            num_done = int(prog.get("num_done", 0))
            if existing_total == N:
                if num_done >= N:
                    required = (
                        "patch_tokens.npy",
                        "actions.npy",
                        "uv_kps.npy",
                        "valid_kp.npy",
                        "rel_t.npy",
                        "manifest.json",
                    )
                    missing = [name for name in required if not (output_dir / name).exists()]
                    if missing:
                        raise FileNotFoundError(
                            f"completed Phase 3 progress has missing payloads: {missing}"
                        )
                    print(
                        f"[dexwm features] Already complete ({N} windows). Use force=True to redo."
                    )
                    return output_dir
                print(f"[dexwm features] Resuming from {num_done}/{N}")
            elif 0 < existing_total < N:
                print(f"[dexwm features] Extending existing {existing_total}→{N} windows in-place")
                _extend_phase3_inplace(output_dir, existing_total, N)
                num_done = existing_total
                _write_progress(
                    progress_path,
                    num_done,
                    N,
                    int(prog.get("errors", 0)),
                    status="running",
                    selection_sha256=selection_sha256,
                    phase2_generation_id=phase2_generation_id,
                    phase2_manifest_sha256=phase2_manifest_sha256,
                    feature_augmentation=config.feature_augmentation,
                    augmentation_seed=int(config.augmentation_seed),
                )
        except Exception as exc:
            raise RuntimeError(
                f"Refusing unsafe Phase 3 resume from {output_dir}: {exc}. "
                "Use a new output directory or --force after preserving provenance."
            ) from exc

    # DINOv2-L/14 output: 448 patches × 1024 dims
    NUM_PATCHES, PATCH_DIM = 448, 1024

    if not config.force and tokens_path.exists() and not progress_path.exists():
        raise RuntimeError(
            f"Refusing Phase 3 reuse because payloads exist without progress: {output_dir}"
        )
    mode = "r+" if (not config.force and tokens_path.exists()) else "w+"
    tokens_mm = open_memmap(
        tokens_path, mode=mode, dtype=np.float16, shape=(N, T, NUM_PATCHES, PATCH_DIM)
    )

    # Hardlink/copy annotations so Phase 2 frames can be deleted after validation.
    annotation_materialization: dict[str, str] = {}
    for fname in ("actions.npy", "uv_kps.npy", "valid_kp.npy", "rel_t.npy"):
        src = frames_dir / fname
        dst = output_dir / fname
        if not src.exists():
            raise FileNotFoundError(f"Phase 2 annotation payload missing: {src}")
        if config.force and (dst.exists() or dst.is_symlink()):
            dst.unlink()
        annotation_materialization[fname] = _materialize_annotation_file(src, dst)
    if config.force:
        for stale_name in ("actions_wrist_se3.npy", "wrist_se3_progress.json"):
            stale_path = output_dir / stale_name
            if stale_path.exists() or stale_path.is_symlink():
                stale_path.unlink()

    # Load Phase 2 frames memmap
    frames_mm = np.load(frames_dir / "frames.npy", mmap_mode="r")

    # Load DINOv2 from upstream DexWM repo
    repo = Path(config.dexwm_repo_dir)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    print(f"[dexwm features] Loading DINOv2-L/14 on {device}...")
    import torch.hub

    torch_hub_dir = Path(torch.hub.get_dir())
    dinov2_weights_path = torch_hub_dir / "checkpoints" / "dinov2_vitl14_pretrain.pth"
    dinov2_source_dir = torch_hub_dir / "facebookresearch_dinov2_main"
    if not dinov2_weights_path.exists() or not dinov2_source_dir.exists():
        raise FileNotFoundError(
            "Pinned local DINOv2 cache artifacts are required for provenance: "
            f"{dinov2_weights_path}, {dinov2_source_dir}"
        )
    dinov2_weights_sha256 = _file_sha256(dinov2_weights_path)
    dinov2_source_sha256 = _python_tree_sha256(dinov2_source_dir)
    dinov2 = torch.hub.load(
        str(dinov2_source_dir),
        "dinov2_vitl14",
        source="local",
    )
    dinov2 = dinov2.to(device).eval()
    for p in dinov2.parameters():
        p.requires_grad_(False)
    # Compile backbone for fused ops (~20% faster)
    try:
        dinov2 = torch.compile(dinov2)
        print("[dexwm features] DINOv2 compiled with torch.compile")
    except Exception as e:
        print(f"[dexwm features] torch.compile skipped: {e}")

    started_at = time.perf_counter()
    batch_size = max(1, int(config.batch_size))
    errors = 0
    oom_retries = 0
    minimum_effective_batch_size = batch_size

    def encode_rows(batch_rows: list[int]) -> list[tuple[list[int], np.ndarray]]:
        nonlocal oom_retries, minimum_effective_batch_size
        minimum_effective_batch_size = min(minimum_effective_batch_size, len(batch_rows))
        frames_batch = np.stack([frames_mm[row] for row in batch_rows], axis=0)
        try:
            videos = _native_seeded_preprocess(
                frames_batch,
                row_ids=[row_ids[row] for row in batch_rows],
                augmentation_seed=config.augmentation_seed,
                mode=config.feature_augmentation,
                device=device,
            )
            bsz, time_steps = int(videos.shape[0]), int(videos.shape[1])
            imgs = videos.reshape(bsz * time_steps, *videos.shape[2:])
            with torch.no_grad():
                patch_embs = dinov2.forward_features(imgs)["x_norm_patchtokens"]
            patch_embs = patch_embs.reshape(bsz, time_steps, NUM_PATCHES, PATCH_DIM)
            if not bool(torch.isfinite(patch_embs).all().item()):
                raise ValueError(
                    f"non-finite DINO tokens for rows {batch_rows[0]}-{batch_rows[-1]}"
                )
            row_energy = patch_embs.float().square().mean(dim=(1, 2, 3))
            if bool((row_energy <= 1e-12).any().item()):
                raise ValueError(
                    f"zero-energy DINO tokens for rows {batch_rows[0]}-{batch_rows[-1]}"
                )
            return [(batch_rows, patch_embs.to(torch.float16).cpu().numpy())]
        except torch.cuda.OutOfMemoryError as exc:
            oom_retries += 1
            torch.cuda.empty_cache()
            if len(batch_rows) <= 1:
                raise RuntimeError(
                    f"CUDA OOM persisted at single-row batch {batch_rows[0]}"
                ) from exc
            midpoint = len(batch_rows) // 2
            return encode_rows(batch_rows[:midpoint]) + encode_rows(batch_rows[midpoint:])

    for batch_start in range(num_done, N, batch_size):
        batch_end = min(batch_start + batch_size, N)
        batch_rows = list(range(batch_start, batch_end))
        try:
            for encoded_rows, patch_embs_np in encode_rows(batch_rows):
                for local_i, row in enumerate(encoded_rows):
                    tokens_mm[row] = patch_embs_np[local_i]
        except Exception as exc:
            errors += 1
            tokens_mm.flush()
            _write_progress(
                progress_path,
                batch_start,
                N,
                errors,
                status="failed",
                failed_batch=[batch_start, batch_end],
                selection_sha256=selection_sha256,
                phase2_generation_id=phase2_generation_id,
                phase2_manifest_sha256=phase2_manifest_sha256,
                feature_augmentation=config.feature_augmentation,
                augmentation_seed=int(config.augmentation_seed),
                oom_retries=oom_retries,
            )
            raise RuntimeError(
                f"DexWM Phase 3 failed closed for rows {batch_start}:{batch_end}: {exc}"
            ) from exc

        done_so_far = batch_end
        if batch_end % (batch_size * 4) == 0 or batch_end == N:
            tokens_mm.flush()

        elapsed = max(1e-6, time.perf_counter() - started_at)
        done_this_run = done_so_far - num_done
        wps = done_this_run / elapsed
        eta = (N - done_so_far) / wps if wps > 0 else -1
        eta_str = f"{eta / 60:.1f}m" if eta >= 0 else "n/a"
        pct = 100.0 * done_so_far / N
        print(
            f"  [{done_so_far}/{N} ({pct:.1f}%)] {wps:.1f} win/s | eta={eta_str} | errors={errors}",
            flush=True,
        )
        _write_progress(
            progress_path,
            done_so_far,
            N,
            errors,
            status="running",
            selection_sha256=selection_sha256,
            phase2_generation_id=phase2_generation_id,
            phase2_manifest_sha256=phase2_manifest_sha256,
            feature_augmentation=config.feature_augmentation,
            augmentation_seed=int(config.augmentation_seed),
            oom_retries=oom_retries,
        )

    tokens_mm.flush()
    elapsed_total = time.perf_counter() - started_at

    manifest = {
        "schema_version": "wm_candidate_selection.dexwm_features.v1",
        "model_type": "dexwm_features",
        "status": "completed",
        "phase2_frames_dir": str(frames_dir),
        "phase2_selection_sha256": selection_sha256,
        "phase2_generation_id": phase2_generation_id,
        "phase2_manifest_sha256": phase2_manifest_sha256,
        "phase2_selection_seed": int(p2.get("selection_seed", -1)),
        "phase2_temporal_seed": int(p2.get("temporal_seed", -1)),
        "selection_sha256": selection_sha256,
        "num_windows": N,
        "T": T,
        "steps": steps,
        "num_patches": NUM_PATCHES,
        "patch_dim": PATCH_DIM,
        "patch_tokens_shape": list(tokens_mm.shape),
        "patch_tokens_dtype": "float16",
        "backbone": "dinov2_vitl14",
        "dinov2_weights_path": str(dinov2_weights_path),
        "dinov2_weights_sha256": dinov2_weights_sha256,
        "dinov2_source_dir": str(dinov2_source_dir),
        "dinov2_python_tree_sha256": dinov2_source_sha256,
        "feature_augmentation": config.feature_augmentation,
        "augmentation_seed": int(config.augmentation_seed),
        "augmentation_semantics": (
            "one deterministic upstream-distributed augmentation per window; "
            "valid for the canonical one-pass fixed-exposure protocol"
            if config.feature_augmentation == "native_seeded"
            else "normalization_only"
        ),
        "annotation_materialization": annotation_materialization,
        "errors": errors,
        "oom_retries": oom_retries,
        "minimum_effective_batch_size": minimum_effective_batch_size,
        "elapsed_seconds": float(elapsed_total),
        "windows_per_sec": float(N / max(elapsed_total, 1e-6)),
        "output_dir": str(output_dir),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    _write_progress(
        progress_path,
        N,
        N,
        errors,
        status="completed",
        selection_sha256=selection_sha256,
        phase2_generation_id=phase2_generation_id,
        phase2_manifest_sha256=phase2_manifest_sha256,
        feature_augmentation=config.feature_augmentation,
        augmentation_seed=int(config.augmentation_seed),
        oom_retries=oom_retries,
    )
    storage_gb = N * T * NUM_PATCHES * PATCH_DIM * 2 / 1e9
    print(
        f"[dexwm features] done ; {N} windows in {elapsed_total:.1f}s "
        f"({manifest['windows_per_sec']:.1f} win/s, {storage_gb:.1f}GB stored, {errors} errors)"
    )
    return output_dir


# ─── V-JEPA2 extraction (delegates to existing pipeline) ─────────────────────


def _extract_vjepa2(config: WMExtractionConfig, output_dir: Path) -> Path:
    """V-JEPA2 extraction: delegates to vjepa2_ac/extraction.py.

    The vjepa2_ac pipeline already implements full extraction to memmap
    (emb.npy + ids.jsonl + progress.json + manifest.json). This function
    is a thin adapter so both model types share the same WMExtractionConfig
    entry point.
    """
    if config.windows_pkl is None:
        raise ValueError("windows_pkl is required for model_type='vjepa2_ac'/'vjepa2_no_ac'")

    # Import here to avoid hard dependency when only using DexWM extraction
    from wm_candidate_selection.world_model.vjepa2_ac.extraction import (
        ExtractionArtifacts,  # noqa: F401
    )

    raise NotImplementedError(
        "V-JEPA2 extraction is handled by the existing vjepa2_ac pipeline "
        "(world_model_train_ac CLI). Call that directly for V-JEPA2 extractions. "
        "This entry point exists for API symmetry with DexWM."
    )
