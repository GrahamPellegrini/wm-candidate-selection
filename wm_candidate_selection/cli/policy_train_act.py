"""Train ACT on indexed EgoDex wrist-action windows."""

from __future__ import annotations

import argparse
from pathlib import Path

from wm_candidate_selection.policy.act.act_trainer import ActTrainConfig, train_act_policy
from wm_candidate_selection.policy.shared.common import parse_csv
from wm_candidate_selection.policy.shared.constants import (
    DEFAULT_ACTION_KEYS,
    DEFAULT_OBSERVATION_KEYS,
    DEFAULT_POLICY_RUN_NAME,
)
from wm_candidate_selection.utils.paths import BenchmarkPaths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train canonical ACT policy from indexed EgoDex windows"
    )
    parser.add_argument("--split", type=str, default="train_part1")
    parser.add_argument("--windows-pkl", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--observation-keys", type=str, default=",".join(DEFAULT_OBSERVATION_KEYS))
    parser.add_argument("--action-keys", type=str, default=",".join(DEFAULT_ACTION_KEYS))
    parser.add_argument("--obs-len", type=int, default=16)
    parser.add_argument("--pred-len", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--eval-ratio", type=float, default=0.1)
    parser.add_argument("--stats-samples", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--episode-split-manifest", type=Path, default=None)
    parser.add_argument("--epoch-samples", type=int, default=None)
    parser.add_argument("--sampler-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--run-name", type=str, default=DEFAULT_POLICY_RUN_NAME)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--resume-in-place", action="store_true")
    parser.add_argument("--resume-epochs-are-additional", action="store_true")
    parser.add_argument("--teacher-decisions", type=Path, default=None)
    parser.add_argument("--teacher-selection-config", type=Path, default=None)
    parser.add_argument("--teacher-comparison-csv", type=Path, default=None)
    parser.add_argument("--teacher-mix-ratio", type=float, default=0.0)
    parser.add_argument("--teacher-override-margin", type=float, default=0.0)
    parser.add_argument("--teacher-uncertainty-threshold", type=float, default=None)
    parser.add_argument("--allow-worse-teacher-immediate", action="store_true")
    parser.add_argument("--teacher-require-shape-non-worse", action="store_true")
    parser.add_argument("--act-chunk-size", type=int, default=16)
    parser.add_argument("--kl-weight", type=float, default=10.0)
    parser.add_argument("--kl-cycle-batches", type=int, default=0)
    parser.add_argument("--kl-cycle-ramp-frac", type=float, default=0.5)
    parser.add_argument("--obs-image-dropout", type=float, default=0.0)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=200)
    parser.add_argument("--log-interval-batches", type=int, default=50)
    parser.add_argument("--checkpoint-selection-mode", type=str, default="eval_loss")
    parser.add_argument("--shape-velocity-loss-weight", type=float, default=0.0)
    parser.add_argument("--shape-acceleration-loss-weight", type=float, default=0.0)
    parser.add_argument("--shape-path-loss-weight", type=float, default=0.0)
    parser.add_argument("--shape-oversmoothing-loss-weight", type=float, default=0.0)
    parser.add_argument("--shape-rotation-velocity-loss-weight", type=float, default=0.0)
    parser.add_argument("--no-task-balanced", action="store_true")
    parser.add_argument("--no-pretrained-backbone", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--ddp-backend", type=str, default="nccl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = BenchmarkPaths.from_env()
    dataset_name = args.split.replace("train_part", "egodex_")
    windows_pkl = (
        args.windows_pkl or paths.index_dir(dataset_name) / "windows_obs16_pred16_s128.pkl"
    )
    output_root = args.output_root or paths.runs_root / "policies" / "act" / "training"
    config = ActTrainConfig(
        windows_pkl=str(windows_pkl),
        split=str(args.split),
        observation_keys=parse_csv(str(args.observation_keys), default=DEFAULT_OBSERVATION_KEYS),
        action_keys=parse_csv(str(args.action_keys), default=DEFAULT_ACTION_KEYS),
        obs_len=int(args.obs_len),
        pred_len=int(args.pred_len),
        image_size=int(args.image_size),
        batch_size=int(args.batch_size),
        epochs=int(args.epochs),
        learning_rate=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
        eval_ratio=float(args.eval_ratio),
        stats_samples=int(args.stats_samples),
        num_workers=int(args.num_workers),
        episode_split_manifest=str(args.episode_split_manifest)
        if args.episode_split_manifest is not None
        else None,
        task_balanced=not bool(args.no_task_balanced),
        epoch_samples=args.epoch_samples,
        sampler_seed=int(args.sampler_seed),
        seed=int(args.seed),
        pretrained_backbone=not bool(args.no_pretrained_backbone),
        act_chunk_size=int(args.act_chunk_size),
        kl_weight=float(args.kl_weight),
        kl_cycle_batches=int(args.kl_cycle_batches),
        kl_cycle_ramp_frac=float(args.kl_cycle_ramp_frac),
        obs_image_dropout=float(args.obs_image_dropout),
        device=str(args.device),
        output_root=str(output_root),
        run_name=str(args.run_name),
        run_id=args.run_id,
        resume_checkpoint=str(args.resume_checkpoint)
        if args.resume_checkpoint is not None
        else None,
        resume_in_place=bool(args.resume_in_place),
        resume_epochs_are_additional=bool(args.resume_epochs_are_additional),
        teacher_decisions=str(args.teacher_decisions)
        if args.teacher_decisions is not None
        else None,
        teacher_selection_config=str(args.teacher_selection_config)
        if args.teacher_selection_config is not None
        else None,
        teacher_comparison_csv=str(args.teacher_comparison_csv)
        if args.teacher_comparison_csv is not None
        else None,
        teacher_mix_ratio=float(args.teacher_mix_ratio),
        teacher_override_margin=float(args.teacher_override_margin),
        teacher_uncertainty_threshold=None
        if args.teacher_uncertainty_threshold is None
        else float(args.teacher_uncertainty_threshold),
        teacher_require_immediate_non_worse=not bool(args.allow_worse_teacher_immediate),
        teacher_require_shape_non_worse=bool(args.teacher_require_shape_non_worse),
        force=bool(args.force),
        max_train_batches=args.max_train_batches,
        max_eval_batches=args.max_eval_batches,
        log_interval_batches=int(args.log_interval_batches),
        checkpoint_selection_mode=str(args.checkpoint_selection_mode),
        shape_velocity_loss_weight=float(args.shape_velocity_loss_weight),
        shape_acceleration_loss_weight=float(args.shape_acceleration_loss_weight),
        shape_path_loss_weight=float(args.shape_path_loss_weight),
        shape_oversmoothing_loss_weight=float(args.shape_oversmoothing_loss_weight),
        shape_rotation_velocity_loss_weight=float(args.shape_rotation_velocity_loss_weight),
        distributed=bool(args.distributed),
        ddp_backend=str(args.ddp_backend),
    )
    out_dir = train_act_policy(config)
    print(out_dir)


if __name__ == "__main__":
    main()
