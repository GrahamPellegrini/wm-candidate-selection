"""Train the V-JEPA2 action head from extracted embeddings."""

from __future__ import annotations

import argparse
from pathlib import Path

from wm_candidate_selection.cli.common import ArgumentParser
from wm_candidate_selection.policy.shared.common import parse_csv
from wm_candidate_selection.policy.shared.constants import DEFAULT_ACTION_KEYS
from wm_candidate_selection.utils.paths import BenchmarkPaths


def parse_args() -> argparse.Namespace:
    parser = ArgumentParser(
        description="Train V-JEPA2-AC action-conditioned transition head from extracted embeddings"
    )
    parser.add_argument("--split_name", type=str, default="train_part1")
    parser.add_argument("--world_model_dir", type=Path, default=None)
    parser.add_argument("--windows_pkl", type=Path, default=None)
    parser.add_argument("--episode_split_manifest", type=Path, default=None)
    parser.add_argument("--train_episode_allowlist", type=Path, default=None)
    parser.add_argument("--transition_pairs_cache", type=Path, default=None)
    parser.add_argument("--output_root", type=Path, default=None)
    parser.add_argument("--action_repr", type=str, default="policy_state_delta")
    parser.add_argument("--action_keys", type=str, default=",".join(DEFAULT_ACTION_KEYS))
    parser.add_argument("--obs_len", type=int, default=16)
    parser.add_argument("--pred_len", type=int, default=16)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--max_pairs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min_delta", type=float, default=0.0001)
    parser.add_argument("--cosine_weight", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--resume_checkpoint", type=Path, default=None)
    parser.add_argument("--stage_exposure_items", type=int, default=None)
    parser.add_argument("--curriculum_condition", type=str, default=None)
    parser.add_argument("--curriculum_stage", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--ddp_backend", type=str, default="nccl")
    parser.add_argument("--ensemble_size", type=int, default=1)
    parser.add_argument("--bootstrap_fraction", type=float, default=1.0)
    parser.add_argument("--member_seed_stride", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from wm_candidate_selection.world_model.vjepa2_ac.trainer import train_action_conditioned_model

    paths = BenchmarkPaths.from_env()
    output_root = (
        args.output_root
        if args.output_root is not None
        else paths.runs_root / "world_model" / "vjepa2_ac" / "training"
    )
    train_action_conditioned_model(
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
        train_episode_allowlist=args.train_episode_allowlist,
        transition_pairs_cache=args.transition_pairs_cache,
        batch_size=int(args.batch_size),
        epochs=int(args.epochs),
        learning_rate=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
        hidden_dim=int(args.hidden_dim),
        dropout=float(args.dropout),
        patience=int(args.patience),
        min_delta=float(args.min_delta),
        cosine_weight=float(args.cosine_weight),
        device=str(args.device),
        num_workers=int(args.num_workers),
        run_name=args.run_name,
        resume_checkpoint=args.resume_checkpoint,
        stage_exposure_items=None
        if args.stage_exposure_items is None
        else int(args.stage_exposure_items),
        curriculum_condition=args.curriculum_condition,
        curriculum_stage=None if args.curriculum_stage is None else int(args.curriculum_stage),
        force=bool(args.force),
        distributed=bool(args.distributed),
        ddp_backend=str(args.ddp_backend),
        ensemble_size=int(args.ensemble_size),
        bootstrap_fraction=float(args.bootstrap_fraction),
        member_seed_stride=int(args.member_seed_stride),
    )


if __name__ == "__main__":
    main()
