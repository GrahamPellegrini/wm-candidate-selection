"""Extract 18D SE3 wrist actions from EgoDex HDF5 files, aligned with Phase 3 extractions.

Reads the index.jsonl from a Phase 2 (dexwm_frames) extraction directory to reproduce
the deterministic frame indices, then reads transforms/leftHand and transforms/rightHand
from EgoDex HDF5 files. Applies _tf_to_policy_state_np (6D rotation + 3D translation)
to produce 9D per wrist, concatenated to 18D total per timestep.

Output: actions_wrist_se3.npy of shape (N, steps, 18) float32
Written into the Phase 3 (dexwm_features) extraction directory.

Usage (inside Docker):
    python3 -m wm_candidate_selection.cli.extract_wrist_se3_actions \\
        --frames-dir runs/fair_training/train_part1/_extractions/dexwm_frames \\
        --features-dir runs/fair_training/train_part1/_extractions/dexwm_features \\
        --egodex-dir data/egodex/raw/train_part1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np
from numpy.lib.format import open_memmap

from wm_candidate_selection.data.wm_extraction import _sample_dexwm_frame_indices

_MAX_CONTEXT_LEN = 120
_NUM_CONTEXT = 8
_T = _NUM_CONTEXT + 1
_STEPS = _T - 1


def _tf_to_policy_state_np(tf_mat: np.ndarray) -> np.ndarray:
    """Convert a 4x4 SE3 matrix to 9D: rot6d (first 2 cols of rotation) + xyz translation."""
    arr = np.asarray(tf_mat, dtype=np.float32)
    rot = arr[:3, :3]
    xyz = arr[:3, 3]
    rot6d = np.concatenate([rot[:, 0], rot[:, 1]])
    return np.concatenate([rot6d, xyz])


def _extract_row(
    clip_file: str,
    frame_seg: float,
    temporal_seed: int,
    total_frames: int,
    egodex_dir: Path | None,
    dataset_root_remap: dict[str, str],
) -> np.ndarray:
    """Extract (steps, 18) float32 SE3 actions for one window."""
    for container_prefix, host_prefix in dataset_root_remap.items():
        if clip_file.startswith(container_prefix):
            clip_file = host_prefix + clip_file[len(container_prefix) :]
            break
    annotation_file = clip_file.replace(".mp4", ".hdf5")
    ann_path = Path(annotation_file)
    if not ann_path.exists():
        raise FileNotFoundError(f"HDF5 not found: {annotation_file}")
    with h5py.File(ann_path, "r") as ann:
        if int(total_frames) <= 0:
            raise ValueError(f"recorded total_frames must be positive, got {total_frames}")
        transform_counts = {
            hand: int(ann["transforms"][hand].shape[0]) for hand in ("leftHand", "rightHand")
        }
        if any((count != int(total_frames) for count in transform_counts.values())):
            raise ValueError(
                f"Frame-count mismatch for {ann_path}: "
                f"recorded={total_frames}, transforms={transform_counts}"
            )
        indices = _sample_dexwm_frame_indices(
            total_frames=int(total_frames),
            frame_seg=frame_seg,
            num_context=_NUM_CONTEXT,
            max_context_len=_MAX_CONTEXT_LEN,
            seed=temporal_seed,
        )
        actions_out = np.zeros((_STEPS, 18), dtype=np.float32)
        for step in range(_STEPS):
            next_idx = int(indices[step + 1])
            lh_mat = np.array(ann["transforms"]["leftHand"][next_idx], dtype=np.float64)
            rh_mat = np.array(ann["transforms"]["rightHand"][next_idx], dtype=np.float64)
            actions_out[step, :9] = _tf_to_policy_state_np(lh_mat)
            actions_out[step, 9:] = _tf_to_policy_state_np(rh_mat)
    return actions_out


def run_extract(
    frames_dir: Path,
    features_dir: Path,
    egodex_dir: Path | None,
    dataset_root_remap: dict[str, str],
    resume: bool = True,
    batch_log_every: int = 1000,
) -> Path:
    frames_dir = Path(frames_dir)
    features_dir = Path(features_dir)
    index_path = frames_dir / "index.jsonl"
    if not index_path.exists():
        raise FileNotFoundError(f"Phase 2 index not found: {index_path}")
    rows: list[dict] = []
    with index_path.open(encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
    N = len(rows)
    feat_manifest_path = features_dir / "manifest.json"
    if not feat_manifest_path.exists():
        raise FileNotFoundError(f"Phase 3 manifest not found: {feat_manifest_path}")
    with feat_manifest_path.open(encoding="utf-8") as fh:
        feat_manifest = json.load(fh)
    feat_N = int(feat_manifest["num_windows"])
    if feat_manifest.get("status") != "completed" or int(feat_manifest.get("errors", -1)) != 0:
        raise ValueError(f"Feature manifest is not clean and completed: {feat_manifest_path}")
    if feat_N != N:
        raise ValueError(f"Frame index has {N} rows but features manifest shows {feat_N} windows")
    frames_manifest_path = frames_dir / "manifest.json"
    if not frames_manifest_path.exists():
        raise FileNotFoundError(f"Phase 2 manifest not found: {frames_manifest_path}")
    frames_manifest = json.loads(frames_manifest_path.read_text(encoding="utf-8"))
    phase2_generation_id = str(frames_manifest.get("phase2_generation_id") or "")
    if len(phase2_generation_id) != 32:
        raise ValueError("Phase 2 manifest lacks a valid generation ID")
    if feat_manifest.get("phase2_generation_id") != phase2_generation_id:
        raise ValueError("Feature extraction belongs to a different Phase 2 generation")
    live_manifest_sha256 = hashlib.sha256(frames_manifest_path.read_bytes()).hexdigest()
    if feat_manifest.get("phase2_manifest_sha256") != live_manifest_sha256:
        raise ValueError("Phase 2 manifest changed after feature extraction")
    phase2_manifest_sha256 = live_manifest_sha256
    for row_idx, entry in enumerate(rows):
        if int(entry.get("row", -1)) != row_idx:
            raise ValueError(f"non-contiguous Phase 2 index at row {row_idx}")
        if int(entry.get("total_frames", 0)) <= 0:
            raise ValueError(f"Phase 2 index row {row_idx} lacks a valid total_frames")
    out_path = features_dir / "actions_wrist_se3.npy"
    progress_path = features_dir / "wrist_se3_progress.json"
    start_row = 0
    if resume and out_path.exists() and progress_path.exists():
        with progress_path.open() as fh:
            prog = json.load(fh)
        if prog.get("selection_sha256") != feat_manifest.get("selection_sha256"):
            raise ValueError(
                "Refusing wrist SE(3) resume because the feature selection hash changed"
            )
        if prog.get("phase2_generation_id") != phase2_generation_id:
            raise ValueError("Refusing wrist SE(3) resume because the Phase 2 generation changed")
        if prog.get("phase2_manifest_sha256") != phase2_manifest_sha256:
            raise ValueError("Refusing wrist SE(3) resume because the Phase 2 manifest changed")
        if int(prog.get("errors", 0)) != 0:
            raise ValueError("Refusing wrist SE(3) resume from an artifact with errors")
        start_row = int(prog.get("completed_rows", 0))
        if not 0 <= start_row <= N:
            raise ValueError(f"Invalid wrist SE(3) completed_rows={start_row} for N={N}")
        print(f"Resuming from row {start_row}/{N}")
    else:
        start_row = 0
    mode = "r+" if start_row > 0 and out_path.exists() else "w+"
    mm = open_memmap(out_path, mode=mode, dtype=np.float32, shape=(N, _STEPS, 18))
    errors = 0
    started = time.time()
    for row_idx in range(start_row, N):
        entry = rows[row_idx]
        try:
            actions = _extract_row(
                clip_file=str(entry["clip_file"]),
                frame_seg=float(entry["frame_seg"]),
                temporal_seed=int(entry["temporal_seed"]),
                total_frames=int(entry["total_frames"]),
                egodex_dir=egodex_dir,
                dataset_root_remap=dataset_root_remap,
            )
            if not np.isfinite(actions).all():
                raise ValueError("non-finite wrist SE(3) actions")
            if float(np.square(actions).mean()) <= 1e-12:
                raise ValueError("zero-energy wrist SE(3) actions")
            mm[row_idx] = actions
        except Exception as exc:
            errors += 1
            mm.flush()
            with progress_path.open("w") as fh:
                json.dump(
                    {
                        "status": "failed",
                        "completed_rows": row_idx,
                        "errors": errors,
                        "failed_row": row_idx,
                        "failed_window_id": entry.get("window_id"),
                        "selection_sha256": feat_manifest.get("selection_sha256"),
                        "phase2_generation_id": phase2_generation_id,
                        "phase2_manifest_sha256": phase2_manifest_sha256,
                    },
                    fh,
                    indent=2,
                )
            raise RuntimeError(
                f"Wrist extraction failed at row {row_idx}, "
                f"window_id={entry.get('window_id')}: {exc}"
            ) from exc
        if (row_idx + 1) % batch_log_every == 0:
            elapsed = time.time() - started
            rate = (row_idx - start_row + 1) / elapsed if elapsed > 0 else 0
            remaining = (N - row_idx - 1) / rate / 60 if rate > 0 else float("inf")
            print(
                f"[{row_idx + 1}/{N}] {rate:.1f} rows/s, "
                f"~{remaining:.1f} min remaining, errors={errors}",
                flush=True,
            )
            mm.flush()
            with progress_path.open("w") as fh:
                json.dump(
                    {
                        "status": "running",
                        "completed_rows": row_idx + 1,
                        "errors": errors,
                        "selection_sha256": feat_manifest.get("selection_sha256"),
                        "phase2_generation_id": phase2_generation_id,
                        "phase2_manifest_sha256": phase2_manifest_sha256,
                    },
                    fh,
                )
    mm.flush()
    elapsed = time.time() - started
    print(f"Done: {N} rows in {elapsed:.1f}s ({N / elapsed:.1f} rows/s), errors={errors}")
    with progress_path.open("w") as fh:
        json.dump(
            {
                "status": "completed",
                "completed_rows": N,
                "errors": errors,
                "elapsed_seconds": elapsed,
                "selection_sha256": feat_manifest.get("selection_sha256"),
                "phase2_generation_id": phase2_generation_id,
                "phase2_manifest_sha256": phase2_manifest_sha256,
            },
            fh,
            indent=2,
        )
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--frames-dir",
        required=True,
        help="Phase 2 dexwm_frames extraction dir (contains index.jsonl)",
    )
    ap.add_argument(
        "--features-dir",
        required=True,
        help="Phase 3 dexwm_features extraction dir (output goes here)",
    )
    ap.add_argument(
        "--egodex-dir", default=None, help="EgoDex dataset root (optional; used for path remapping)"
    )
    ap.add_argument(
        "--container-prefix",
        default=None,
        help="Container dataset prefix to remap",
    )
    ap.add_argument(
        "--host-prefix",
        default=None,
        help="Host dataset prefix (default: inferred from --egodex-dir)",
    )
    ap.add_argument(
        "--no-resume", action="store_true", help="Start from scratch even if partial output exists"
    )
    ap.add_argument("--batch-log-every", type=int, default=1000)
    args = ap.parse_args()
    dataset_root_remap: dict[str, str] = {}
    if args.host_prefix:
        if not args.container_prefix:
            ap.error("--host-prefix requires explicit --container-prefix")
        dataset_root_remap[args.container_prefix] = args.host_prefix
    elif args.egodex_dir:
        pass
    run_extract(
        frames_dir=Path(args.frames_dir),
        features_dir=Path(args.features_dir),
        egodex_dir=Path(args.egodex_dir) if args.egodex_dir else None,
        dataset_root_remap=dataset_root_remap,
        resume=not args.no_resume,
        batch_log_every=args.batch_log_every,
    )


if __name__ == "__main__":
    main()
