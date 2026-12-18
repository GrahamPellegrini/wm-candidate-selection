"""Train Diffusion Policy with Transformer backbone (DP-T)."""

from __future__ import annotations

import argparse
from pathlib import Path

from wm_candidate_selection.policy.diffusion.diffusion_trainer import (
    DiffusionTrainConfig,
    train_diffusion,
)
from wm_candidate_selection.policy.shared.constants import (
    DEFAULT_POLICY_RUN_NAME,
)
from wm_candidate_selection.utils.paths import BenchmarkPaths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train DP-T (Diffusion Policy Transformer) on EgoDex windows"
    )
    parser.add_argument("--split", type=str, default="train_part1")
    parser.add_argument("--windows-pkl", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--obs-len", type=int, default=16)
    parser.add_argument("--pred-len", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--eval-ratio", type=float, default=0.1)
    parser.add_argument("--stats-samples", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--observation-keys",
        type=str,
        default=None,
        help="Comma-separated observation keys (default: egodex defaults)",
    )
    parser.add_argument(
        "--action-keys",
        type=str,
        default=None,
        help="Comma-separated action keys (default: egodex defaults)",
    )
    parser.add_argument("--run-name", type=str, default=DEFAULT_POLICY_RUN_NAME)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--resume-in-place", action="store_true")
    parser.add_argument("--resume-epochs-are-additional", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=200)
    parser.add_argument("--log-interval-batches", type=int, default=50)
    parser.add_argument("--no-pretrained-backbone", action="store_true")
    parser.add_argument(
        "--distributed", action="store_true", help="Enable DDP (launch via torchrun)"
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--obs-feat-dim", type=int, default=512)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--d-cond", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num-train-timesteps", type=int, default=100)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = BenchmarkPaths.from_env()
    dataset_name = args.split.replace("train_part", "egodex_")
    windows_pkl = str(
        args.windows_pkl or paths.index_dir(dataset_name) / "windows_obs16_pred16_s128.pkl"
    )
    config = DiffusionTrainConfig(
        windows_pkl=windows_pkl,
        split=args.split,
        obs_len=args.obs_len,
        pred_len=args.pred_len,
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        eval_ratio=args.eval_ratio,
        stats_samples=args.stats_samples,
        num_workers=args.num_workers,
        seed=args.seed,
        pretrained_backbone=not args.no_pretrained_backbone,
        distributed=bool(args.distributed),
        device=args.device,
        output_root=str(args.output_root) if args.output_root else None,
        run_name=args.run_name,
        run_id=args.run_id,
        resume_checkpoint=str(args.resume_checkpoint) if args.resume_checkpoint else None,
        resume_in_place=bool(args.resume_in_place),
        resume_epochs_are_additional=bool(args.resume_epochs_are_additional),
        max_train_batches=args.max_train_batches,
        max_eval_batches=args.max_eval_batches,
        log_interval_batches=args.log_interval_batches,
        force=args.force,
        obs_feat_dim=args.obs_feat_dim,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_cond=args.d_cond,
        dropout=args.dropout,
        num_train_timesteps=args.num_train_timesteps,
        num_inference_steps=args.num_inference_steps,
    )
    output_dir = train_diffusion(config)
    print(f"[policy_train_diffusion] output: {output_dir}")


if __name__ == "__main__":
    main()
