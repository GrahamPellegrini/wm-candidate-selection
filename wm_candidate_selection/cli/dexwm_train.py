"""Train DexWM using an explicitly patched external checkout."""

from __future__ import annotations

import argparse
from pathlib import Path

from wm_candidate_selection.utils.paths import BenchmarkPaths
from wm_candidate_selection.world_model.dexwm.training import (
    DexWMTrainingConfig,
    run_dexwm_training,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train DexWM through a benchmark split-controlled wrapper"
    )
    parser.add_argument("--split", type=str, default="train_part1")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--run-name", type=str, default="dexwm_egodex")
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--egodex-train-dir", type=Path, default=None)
    parser.add_argument("--egodex-val-dir", type=Path, default=None)
    parser.add_argument("--dataset-mode", type=str, default="egodex", choices=["egodex"])
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--max-context-len", type=int, default=120)
    parser.add_argument("--num-context", type=int, default=8)
    parser.add_argument("--eval-freq", type=int, default=100)
    parser.add_argument("--do-eval", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--max-lr", type=float, default=1e-05)
    parser.add_argument("--weight-decay", type=float, default=1e-05)
    parser.add_argument("--kp-weight", type=float, default=100.0)
    parser.add_argument("--action-dim", type=int, default=132)
    parser.add_argument(
        "--action-diff",
        action="store_true",
        help="Pass actions flat to CDiT (no curr/next split). Required for 18D SE3 wrist actions.",
    )
    parser.add_argument(
        "--keys",
        type=str,
        default="all",
        help="Key set for upstream YAML. Use 'wrist_se3' with --action-dim 18.",
    )
    parser.add_argument("--hidden-dim", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=32)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--mlp-ratio", type=float, default=2.0)
    parser.add_argument("--do-compile", action="store_true")
    parser.add_argument("--use-fsdp", action="store_true")
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument(
        "--fixed-exposure-items",
        type=int,
        default=None,
        help="Enable independent fail-closed fixed-exposure validation for this many items.",
    )
    parser.add_argument("--expected-selection-sha256", type=str, default=None)
    parser.add_argument("--protocol-plan", type=Path, default=None)
    parser.add_argument("--pretrain-validation-report", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--reset-training-state",
        action="store_true",
        help="Load model weights only; reset counters for progressive training.",
    )
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--extracted-train-dir", type=Path, default=None)
    parser.add_argument("--extracted-val-dir", type=Path, default=None)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = BenchmarkPaths.from_env()
    output_root = args.output_root or paths.runs_root / "egodex" / "dexwm_train"
    egodex_train_dir = args.egodex_train_dir or paths.data_root / "egodex" / "raw" / str(args.split)
    config = DexWMTrainingConfig(
        split_name=str(args.split),
        output_root=Path(output_root),
        run_name=str(args.run_name),
        repo_dir=Path(args.repo_dir),
        egodex_train_dir=Path(egodex_train_dir),
        egodex_val_dir=None if args.egodex_val_dir is None else Path(args.egodex_val_dir),
        droid_root_dir=None,
        dataset_mode=str(args.dataset_mode),
        prepare_only=bool(args.prepare_only),
        force=bool(args.force),
        devices=int(args.devices),
        max_context_len=int(args.max_context_len),
        num_context=int(args.num_context),
        image_size=int(args.image_size),
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        epochs=int(args.epochs),
        eval_freq=int(args.eval_freq),
        do_eval=bool(args.do_eval),
        learning_rate=float(args.learning_rate),
        max_lr=float(args.max_lr),
        weight_decay=float(args.weight_decay),
        kp_weight=float(args.kp_weight),
        action_dim=int(args.action_dim),
        action_diff=bool(args.action_diff),
        keys=str(args.keys),
        hidden_dim=int(args.hidden_dim),
        depth=int(args.depth),
        num_heads=int(args.num_heads),
        mlp_ratio=float(args.mlp_ratio),
        do_compile=bool(args.do_compile),
        use_fsdp=bool(args.use_fsdp),
        global_seed=int(args.global_seed),
        fixed_exposure_items=None
        if args.fixed_exposure_items is None
        else int(args.fixed_exposure_items),
        expected_selection_sha256=args.expected_selection_sha256,
        protocol_plan_path=None if args.protocol_plan is None else Path(args.protocol_plan),
        pretrain_validation_report=None
        if args.pretrain_validation_report is None
        else Path(args.pretrain_validation_report),
        resume=None if args.resume is None else Path(args.resume),
        reset_training_state=bool(args.reset_training_state),
        max_train_batches=None if args.max_train_batches is None else int(args.max_train_batches),
        extracted_train_dir=None
        if args.extracted_train_dir is None
        else Path(args.extracted_train_dir),
        extracted_val_dir=None if args.extracted_val_dir is None else Path(args.extracted_val_dir),
    )
    out_dir = run_dexwm_training(config)
    print(out_dir)


if __name__ == "__main__":
    main()
