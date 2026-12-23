"""Evaluate native DexWM predictions with training-only support."""

from __future__ import annotations

import argparse
from pathlib import Path

from wm_candidate_selection.utils.paths import BenchmarkPaths
from wm_candidate_selection.world_model.dexwm.native_eval import (
    DexWMNativeEvalConfig,
    run_dexwm_native_eval,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run native upstream-DexWM retrieval evaluation")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--baseline-run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--windows-pkl", type=Path, required=True)
    parser.add_argument("--bank-windows-pkl", type=Path, default=None)
    parser.add_argument("--bank-emb-dir", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--mode", type=str, choices=["hybrid", "world_model"], default="world_model"
    )
    parser.add_argument("--diffusion-candidates-run-dir", type=Path, default=None)
    parser.add_argument("--dp-branch", type=str, choices=["b2", "b3"], default=None)
    parser.add_argument("--retrieval-topk", type=int, default=4)
    parser.add_argument("--support-windows-per-task", type=int, default=256)
    parser.add_argument("--support-seed", type=int, default=42)
    parser.add_argument(
        "--support-task-scoped",
        action="store_true",
        help=(
            "Use task labels to restrict support retrieval. Ablation only; hea"
            "dline evaluation is global."
        ),
    )
    parser.add_argument(
        "--support-split-role",
        choices=["training_only", "evaluation_transductive"],
        default=None,
        help="Required provenance label for frozen-candidate support data",
    )
    parser.add_argument("--candidate-batch-size", type=int, default=1)
    parser.add_argument("--window-ids-file", type=Path, default=None)
    parser.add_argument("--limit-windows", type=int, default=None)
    parser.add_argument("--single-window-index", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--allow-transductive-support", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = BenchmarkPaths.from_env()
    output_root = args.output_root or paths.runs_root / "egodex" / "policy_guard_dexwm_native"
    out = run_dexwm_native_eval(
        DexWMNativeEvalConfig(
            allow_transductive_support=args.allow_transductive_support,
            split=str(args.split),
            baseline_run_dir=args.baseline_run_dir,
            checkpoint_path=args.checkpoint_path,
            windows_pkl=args.windows_pkl,
            bank_windows_pkl=args.bank_windows_pkl,
            bank_emb_dir=args.bank_emb_dir,
            output_root=output_root,
            repo_dir=args.repo_dir,
            device=str(args.device),
            mode=str(args.mode),
            diffusion_candidates_run_dir=args.diffusion_candidates_run_dir,
            dp_branch=args.dp_branch,
            retrieval_topk=int(args.retrieval_topk),
            support_windows_per_task=int(args.support_windows_per_task),
            support_seed=int(args.support_seed),
            support_task_scoped=bool(args.support_task_scoped),
            support_split_role="unspecified"
            if args.support_split_role is None
            else str(args.support_split_role),
            candidate_batch_size=int(args.candidate_batch_size),
            limit_windows=args.limit_windows,
            single_window_index=args.single_window_index,
            window_ids_file=args.window_ids_file,
            num_shards=int(args.num_shards),
            shard_index=int(args.shard_index),
            resume=not bool(args.no_resume),
        )
    )
    print(out)


if __name__ == "__main__":
    main()
