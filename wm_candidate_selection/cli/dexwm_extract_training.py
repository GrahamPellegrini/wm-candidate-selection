"""Pre-extract DexWM training data to numpy memmaps (Phase 2 and Phase 3).

Phase 2 - frames:
  Decode MP4 + read HDF5 → uint8 frames + annotations.
  Eliminates 20-25s MP4 decode per batch. DINOv2 still runs at train time.
  Speedup: ~3-4x. Storage: 2.4MB/window (10k=24GB, 100k=240GB).

Phase 3 - features:
  Load Phase 2 frames → DINOv2 GPU pass → bfloat16 patch tokens.
  Training becomes CDiT-only (~1-2s/batch). Speedup: ~100x total.
  Storage: 8.3MB/window (10k=83GB, 100k=830GB).

Examples:
    # Phase 2 only (frames):
    python3 -m wm_candidate_selection.cli.dexwm_extract_training phase2 \\
        --egodex-dir data/egodex/raw/train_part1 \\
        --output-dir runs/extractions/dexwm/frames/train_part1 \\
        --limit-windows 10000

    # Phase 3 (features, requires phase2 first):
    python3 -m wm_candidate_selection.cli.dexwm_extract_training phase3 \\
        --frames-dir runs/extractions/dexwm/frames/train_part1 \\
        --output-dir runs/extractions/dexwm/features/train_part1 \\
        --dexwm-repo-dir upstream/dexwm \\
        --device cuda --batch-size 32
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _add_shared_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--limit-windows", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--selection-seed", type=int, default=42)
    p.add_argument("--temporal-seed", type=int, default=0)
    p.add_argument(
        "--expected-selection-sha256",
        type=str,
        default=None,
        help="Frozen protocol selection hash; mismatch fails before payload allocation.",
    )
    p.add_argument("--force", action="store_true")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DexWM training data pre-extraction")
    sub = parser.add_subparsers(dest="phase", required=True)
    p2 = sub.add_parser("phase2", help="Extract raw frames + annotations")
    p2.add_argument("--egodex-dir", type=Path, action="append", required=True)
    p2.add_argument("--num-context", type=int, default=8)
    p2.add_argument("--max-context-len", type=int, default=120)
    p2.add_argument("--image-size", type=int, default=224)
    _add_shared_args(p2)
    p3 = sub.add_parser("phase3", help="Extract DINOv2 patch tokens from Phase 2 frames")
    p3.add_argument("--frames-dir", type=Path, required=True, help="Phase 2 output directory")
    p3.add_argument("--dexwm-repo-dir", type=Path, required=True)
    p3.add_argument("--device", type=str, default="cuda")
    p3.add_argument(
        "--feature-augmentation",
        choices=("native_seeded", "none"),
        default="native_seeded",
        help="Canonical fixed-exposure training uses one seeded native augmentation per window.",
    )
    p3.add_argument("--augmentation-seed", type=int, default=0)
    _add_shared_args(p3)
    return parser.parse_args()


def main() -> None:
    sys.path.insert(0, str(Path(__file__).parents[1]))
    args = parse_args()
    from wm_candidate_selection.data.wm_extraction import WMExtractionConfig, run_wm_extraction

    if args.phase == "phase2":
        n = args.limit_windows or 462000
        print("DexWM Phase 2 (frames) extraction")
        print(f"  egodex_dir:    {', '.join((str(p) for p in args.egodex_dir))}")
        print(f"  output_dir:    {args.output_dir}")
        print(f"  limit_windows: {args.limit_windows or 'all'}")
        print(f"  Storage est:   ~{n * 2.4 / 1024:.0f} GB")
        config = WMExtractionConfig(
            model_type="dexwm_frames",
            egodex_dirs=args.egodex_dir,
            output_dir=args.output_dir,
            num_context=args.num_context,
            max_context_len=args.max_context_len,
            image_size=args.image_size,
            batch_size=args.batch_size,
            limit_windows=args.limit_windows,
            selection_seed=args.selection_seed,
            temporal_seed=args.temporal_seed,
            expected_selection_sha256=args.expected_selection_sha256,
            force=args.force,
        )
    else:
        n = args.limit_windows or 462000
        print("DexWM Phase 3 (DINOv2 features) extraction")
        print(f"  frames_dir:    {args.frames_dir}")
        print(f"  output_dir:    {args.output_dir}")
        print(f"  device:        {args.device}")
        print(f"  Storage est:   ~{n * 8.3 / 1024:.0f} GB")
        config = WMExtractionConfig(
            model_type="dexwm_features",
            frames_dir=args.frames_dir,
            output_dir=args.output_dir,
            dexwm_repo_dir=args.dexwm_repo_dir,
            device=args.device,
            batch_size=args.batch_size,
            limit_windows=args.limit_windows,
            selection_seed=args.selection_seed,
            temporal_seed=args.temporal_seed,
            feature_augmentation=args.feature_augmentation,
            augmentation_seed=args.augmentation_seed,
            expected_selection_sha256=args.expected_selection_sha256,
            force=args.force,
        )
    print()
    out_dir = run_wm_extraction(config)
    print(f"\nExtraction complete: {out_dir}")
    if args.phase == "phase2":
        print(f"\nNext: run phase3 with --frames-dir {out_dir}")
        print(f"Or set DexWMTrainingConfig.extracted_train_dir = {out_dir} (3-4x speedup)")
    else:
        print(f"\nSet DexWMTrainingConfig.extracted_train_dir = {out_dir} (100x speedup)")


if __name__ == "__main__":
    main()
