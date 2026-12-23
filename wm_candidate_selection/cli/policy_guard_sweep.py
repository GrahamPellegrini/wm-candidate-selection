"""Policy guard sweep: command arguments and benchmark operation."""

from __future__ import annotations

import argparse
from pathlib import Path

from wm_candidate_selection.cli.common import parse_float_csv, parse_int_csv, parse_str_csv
from wm_candidate_selection.utils.paths import BenchmarkPaths
from wm_candidate_selection.world_model.vjepa2_ac.guard_sweep import (
    PolicyGuardSweepConfig,
    run_policy_guard_sweep,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run bounded selector hyperparameter sweeps for benchmark Lookahead"
    )
    parser.add_argument("--split", type=str, default="train_part1")
    parser.add_argument("--baseline-run-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--adapter-json", type=Path, default=None)
    parser.add_argument("--world-model-dir", type=Path, default=None)
    parser.add_argument("--windows-pkl", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--eval-ratio", type=float, default=None)
    parser.add_argument("--sampler-seed", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=32)
    parser.add_argument("--limit-windows", type=int, default=1024)
    parser.add_argument("--single-window-index", type=int, default=None)
    parser.add_argument("--window-ids-file", type=Path, default=None)
    parser.add_argument("--bank-windows-per-task", type=int, default=256)
    parser.add_argument("--goal-weight", type=float, default=1.0)
    parser.add_argument("--action-repr", type=str, default="policy_state_delta")
    parser.add_argument("--candidate-source", type=str, default="retrieval")
    parser.add_argument("--planner-parameterization", type=str, default="basis_groups")
    parser.add_argument("--planner-num-samples", type=int, default=64)
    parser.add_argument("--planner-iterations", type=int, default=3)
    parser.add_argument("--planner-elite-fraction", type=float, default=0.25)
    parser.add_argument("--planner-return-topk", type=int, default=4)
    parser.add_argument("--planner-noise-scale", type=float, default=0.05)
    parser.add_argument("--planner-min-std-scale", type=float, default=0.02)
    parser.add_argument("--planner-std-decay", type=float, default=0.7)
    parser.add_argument("--planner-basis-rank", type=int, default=4)
    parser.add_argument("--planner-seed", type=int, default=None)
    parser.add_argument("--uncertainty-weight", type=float, default=0.25)
    parser.add_argument("--uncertainty-threshold", type=float, default=0.14)
    parser.add_argument("--selection-mode", type=str, default="act_first_constrained")
    parser.add_argument("--override-margins", type=str, default="0.05,0.1,0.25,0.5")
    parser.add_argument("--support-weights", type=str, default="0.1,0.15")
    parser.add_argument("--action-ood-weights", type=str, default="0.1")
    parser.add_argument("--policy-deviation-weights", type=str, default="0.05")
    parser.add_argument("--retrieval-topks", type=str, default="4")
    parser.add_argument("--retrieval-metrics", type=str, default="hybrid")
    parser.add_argument("--min-progress-gains-over-act", type=str, default="0.0,0.25,0.5")
    parser.add_argument("--max-support-increases-over-act", type=str, default="0.25,0.5")
    parser.add_argument("--max-action-ood-increases-over-act", type=str, default="0.0,0.25")
    parser.add_argument("--max-uncertainty-increase-over-act", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = BenchmarkPaths.from_env()
    output_root = args.output_root or paths.runs_root / "egodex" / "policy_guard_sweep"
    out_dir = run_policy_guard_sweep(
        PolicyGuardSweepConfig(
            split=str(args.split),
            baseline_run_dir=str(args.baseline_run_dir)
            if args.baseline_run_dir is not None
            else None,
            output_root=str(output_root),
            checkpoint_path=str(args.checkpoint_path) if args.checkpoint_path is not None else None,
            adapter_json=str(args.adapter_json) if args.adapter_json is not None else None,
            world_model_dir=str(args.world_model_dir) if args.world_model_dir is not None else None,
            windows_pkl=str(args.windows_pkl) if args.windows_pkl is not None else None,
            batch_size=args.batch_size,
            num_workers=int(args.num_workers),
            device=str(args.device),
            eval_ratio=args.eval_ratio,
            sampler_seed=args.sampler_seed,
            seed=args.seed,
            max_eval_batches=args.max_eval_batches,
            limit_windows=args.limit_windows,
            single_window_index=args.single_window_index,
            window_ids_file=str(args.window_ids_file) if args.window_ids_file is not None else None,
            bank_windows_per_task=int(args.bank_windows_per_task),
            goal_weight=float(args.goal_weight),
            action_repr=str(args.action_repr),
            candidate_source=str(args.candidate_source),
            planner_parameterization=str(args.planner_parameterization),
            planner_num_samples=int(args.planner_num_samples),
            planner_iterations=int(args.planner_iterations),
            planner_elite_fraction=float(args.planner_elite_fraction),
            planner_return_topk=int(args.planner_return_topk),
            planner_noise_scale=float(args.planner_noise_scale),
            planner_min_std_scale=float(args.planner_min_std_scale),
            planner_std_decay=float(args.planner_std_decay),
            planner_basis_rank=int(args.planner_basis_rank),
            planner_seed=args.planner_seed,
            uncertainty_weight=float(args.uncertainty_weight),
            uncertainty_threshold=None
            if args.uncertainty_threshold is None
            else float(args.uncertainty_threshold),
            selection_mode=str(args.selection_mode),
            override_margins=parse_float_csv(args.override_margins),
            support_weights=parse_float_csv(args.support_weights),
            action_ood_weights=parse_float_csv(args.action_ood_weights),
            policy_deviation_weights=parse_float_csv(args.policy_deviation_weights),
            retrieval_topks=parse_int_csv(args.retrieval_topks),
            retrieval_metrics=parse_str_csv(args.retrieval_metrics),
            min_progress_gains_over_act=parse_float_csv(args.min_progress_gains_over_act),
            max_support_increases_over_act=parse_float_csv(args.max_support_increases_over_act),
            max_action_ood_increases_over_act=parse_float_csv(
                args.max_action_ood_increases_over_act
            ),
            max_uncertainty_increase_over_act=float(args.max_uncertainty_increase_over_act),
        )
    )
    print(out_dir)


if __name__ == "__main__":
    main()
