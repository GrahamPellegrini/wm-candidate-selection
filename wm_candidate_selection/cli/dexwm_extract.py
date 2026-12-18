"""Extract DINOv2 embeddings from EgoDex windows for DexWM scoring."""

from __future__ import annotations

import argparse
from pathlib import Path

from wm_candidate_selection.utils.paths import BenchmarkPaths
from wm_candidate_selection.world_model.dexwm.extraction import (
    DexWMExtractionConfig,
    run_dexwm_extraction,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract DINOv2 latents from EgoDex windows for DexWM"
    )
    parser.add_argument("--split", type=str, default="train_part1")
    parser.add_argument("--windows-pkl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--weights-path", type=Path, default=None)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--pred-len", type=int, default=16)
    parser.add_argument("--obs-len", type=int, default=1)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit-windows", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = BenchmarkPaths.from_env()
    windows_pkl = str(args.windows_pkl)
    if args.output_dir:
        output_dir = str(args.output_dir)
    else:
        output_dir = str(paths.runs_root / "egodex" / "dexwm_extract" / args.split)
    config = DexWMExtractionConfig(
        windows_pkl=windows_pkl,
        output_dir=output_dir,
        split=args.split,
        image_size=args.image_size,
        batch_size=args.batch_size,
        device=args.device,
        weights_path=str(args.weights_path) if args.weights_path else None,
        action_dim=args.action_dim,
        pred_len=args.pred_len,
        obs_len=args.obs_len,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        limit_windows=args.limit_windows,
        force=args.force,
    )
    result = run_dexwm_extraction(config)
    print(f"[dexwm_extract] done: {result}")


if __name__ == "__main__":
    main()
