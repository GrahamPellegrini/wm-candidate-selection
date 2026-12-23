"""Extract V-JEPA2 embeddings for an explicit window index."""

from __future__ import annotations

import argparse
from pathlib import Path

from wm_candidate_selection.cli.common import ArgumentParser
from wm_candidate_selection.utils.paths import BenchmarkPaths
from wm_candidate_selection.world_model.vjepa2_ac.pipeline import build_vjepa2_ac_index


def parse_args() -> argparse.Namespace:
    parser = ArgumentParser(
        description="Build V-JEPA2-AC feature index from semantic or lean window conditioning"
    )
    parser.add_argument("--split_name", type=str, default="train_part1")
    parser.add_argument("--windows_pkl", type=Path, default=None)
    parser.add_argument("--semantic_dir", type=Path, default=None)
    parser.add_argument("--pose_dir", type=Path, default=None)
    parser.add_argument("--world_model_root", type=Path, default=None)
    parser.add_argument("--model_id", type=str, default=None)
    parser.add_argument("--conditioning_mode", type=str, default="semantic")
    parser.add_argument("--max_windows", type=int, default=2000)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--k_frames", type=int, default=1)
    parser.add_argument("--frame_sampling", type=str, default="even")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--allow_stub", action="store_true")
    parser.add_argument("--required_use", type=str, default="noncommercial_research")
    parser.add_argument("--embedding_dim", type=int, default=1024)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_idx", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if int(args.num_shards) < 1:
        raise ValueError("--num_shards must be >= 1")
    if int(args.shard_idx) < 0 or int(args.shard_idx) >= int(args.num_shards):
        raise ValueError(f"--shard_idx must be in [0, {int(args.num_shards) - 1}]")
    paths = BenchmarkPaths.from_env()
    world_model_root = (
        args.world_model_root
        if args.world_model_root is not None
        else paths.runs_root / "world_model" / "vjepa2_ac"
    )
    build_vjepa2_ac_index(
        split_name=str(args.split_name),
        windows_pkl=args.windows_pkl,
        semantic_dir=args.semantic_dir,
        pose_dir=args.pose_dir,
        world_model_root=Path(world_model_root),
        model_id=args.model_id,
        conditioning_mode=str(args.conditioning_mode),
        max_windows=None if args.full else int(args.max_windows),
        full=bool(args.full),
        batch_size=int(args.batch_size),
        k_frames=int(args.k_frames),
        frame_sampling=str(args.frame_sampling),
        force=bool(args.force),
        run_name=args.run_name,
        device=str(args.device),
        allow_stub=bool(args.allow_stub),
        required_use=str(args.required_use),
        embedding_dim=int(args.embedding_dim),
        num_shards=int(args.num_shards),
        shard_idx=int(args.shard_idx),
    )


if __name__ == "__main__":
    main()
