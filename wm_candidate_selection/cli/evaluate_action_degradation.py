"""Evaluate the action-degradation control on saved embeddings."""

from __future__ import annotations

import argparse
from pathlib import Path

from wm_candidate_selection.cli.common import ArgumentParser
from wm_candidate_selection.policy.shared.common import parse_csv
from wm_candidate_selection.policy.shared.constants import DEFAULT_ACTION_KEYS
from wm_candidate_selection.utils.paths import BenchmarkPaths


def parse_args() -> argparse.Namespace:
    parser = ArgumentParser(description="Evaluate the action-degradation control")
    parser.add_argument("--split_name", type=str, default="train_part1")
    parser.add_argument("--world_model_dir", type=Path, default=None)
    parser.add_argument("--windows_pkl", type=Path, default=None)
    parser.add_argument("--episode_split_manifest", type=Path, default=None)
    parser.add_argument("--output_root", type=Path, default=None)
    parser.add_argument("--action_repr", type=str, default="policy_state_delta")
    parser.add_argument("--action_keys", type=str, default=",".join(DEFAULT_ACTION_KEYS))
    parser.add_argument("--obs_len", type=int, default=16)
    parser.add_argument("--pred_len", type=int, default=16)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--max_pairs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--reference_checkpoint", type=Path, default=None)
    parser.add_argument("--action_adapter_strategy", type=str, default="wrist_plus_gripper")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--ddp_backend", type=str, default="nccl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from wm_candidate_selection.world_model.pointworld.trainer import (
        run_action_degradation_evaluation,
    )

    paths = BenchmarkPaths.from_env()
    output_root = (
        args.output_root
        if args.output_root is not None
        else paths.runs_root / "world_model" / "pointworld" / "training"
    )
    run_action_degradation_evaluation(
        split_name=str(args.split_name),
        world_model_dir=args.world_model_dir,
        windows_pkl=args.windows_pkl,
        output_root=Path(output_root),
        action_repr=str(args.action_repr),
        action_keys=parse_csv(str(args.action_keys), default=DEFAULT_ACTION_KEYS),
        obs_len=int(args.obs_len),
        pred_len=int(args.pred_len),
        val_ratio=float(args.val_ratio),
        max_pairs=None if args.max_pairs is None else int(args.max_pairs),
        seed=int(args.seed),
        episode_split_manifest=args.episode_split_manifest,
        batch_size=int(args.batch_size),
        epochs=int(args.epochs),
        device=str(args.device),
        num_workers=int(args.num_workers),
        run_name=args.run_name,
        reference_checkpoint=args.reference_checkpoint,
        action_adapter_strategy=str(args.action_adapter_strategy),
        force=bool(args.force),
        distributed=bool(args.distributed),
        ddp_backend=str(args.ddp_backend),
    )


if __name__ == "__main__":
    main()
