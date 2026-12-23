"""Lewm objective sweep: command arguments and benchmark operation."""

from __future__ import annotations

import argparse
from pathlib import Path

from wm_candidate_selection.cli.common import parse_float_csv, parse_str_csv
from wm_candidate_selection.utils.paths import BenchmarkPaths
from wm_candidate_selection.world_model.lewm.objective_sweep import (
    LewmObjectiveSweepConfig,
    run_lewm_objective_sweep,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run bounded objective sweeps for the current LeWM branch"
    )
    parser.add_argument("--split", type=str, default="train_part1")
    parser.add_argument("--baseline-run-dir", type=Path, default=None)
    parser.add_argument("--export-dir", type=Path, default=None)
    parser.add_argument("--pilot-dir", type=Path, default=None)
    parser.add_argument("--windows-pkl", type=Path, default=None)
    parser.add_argument("--window-ids-file", type=Path, default=None)
    parser.add_argument("--require-window-ids-file", action="store_true")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--limit-windows", type=int, default=48)
    parser.add_argument("--single-window-index", type=int, default=None)
    parser.add_argument("--max-examples", type=int, default=12)
    parser.add_argument("--baseline-label", type=str, default="policy_guard")
    parser.add_argument("--candidate-label", type=str, default="policy_guard_lewm")
    parser.add_argument("--modes", type=str, default="hybrid")
    parser.add_argument("--override-margins", type=str, default="0.25,0.5,1.0")
    parser.add_argument("--deviation-penalty-weights", type=str, default="0.0,1.0")
    parser.add_argument("--support-penalty-weights", type=str, default="0.0,1.0,4.0")
    parser.add_argument("--planner-parameterizations", type=str, default="support_mix")
    parser.add_argument("--planner-num-samples", type=int, default=64)
    parser.add_argument("--planner-iterations", type=int, default=3)
    parser.add_argument("--planner-elite-fraction", type=float, default=0.25)
    parser.add_argument("--planner-return-topk", type=int, default=4)
    parser.add_argument("--planner-noise-scale", type=float, default=0.05)
    parser.add_argument("--planner-min-std-scale", type=float, default=0.02)
    parser.add_argument("--planner-std-decay", type=float, default=0.7)
    parser.add_argument("--planner-basis-rank", type=int, default=4)
    parser.add_argument("--planner-seed", type=int, default=42)
    parser.add_argument("--selection-mode", type=str, default="lewm_objective_sweep")
    parser.add_argument("--reference-compare-run-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = BenchmarkPaths.from_env()
    output_root = args.output_root or paths.runs_root / "egodex" / "lewm_objective_sweep"
    out_dir = run_lewm_objective_sweep(
        LewmObjectiveSweepConfig(
            split=str(args.split),
            baseline_run_dir=str(args.baseline_run_dir)
            if args.baseline_run_dir is not None
            else None,
            export_dir=str(args.export_dir) if args.export_dir is not None else None,
            pilot_dir=str(args.pilot_dir) if args.pilot_dir is not None else None,
            windows_pkl=str(args.windows_pkl) if args.windows_pkl is not None else None,
            window_ids_file=str(args.window_ids_file) if args.window_ids_file is not None else None,
            require_window_ids_file=bool(args.require_window_ids_file),
            output_root=str(output_root),
            limit_windows=args.limit_windows,
            single_window_index=args.single_window_index,
            max_examples=int(args.max_examples),
            baseline_label=str(args.baseline_label),
            candidate_label=str(args.candidate_label),
            modes=parse_str_csv(args.modes),
            override_margins=parse_float_csv(args.override_margins),
            deviation_penalty_weights=parse_float_csv(args.deviation_penalty_weights),
            support_penalty_weights=parse_float_csv(args.support_penalty_weights),
            planner_parameterizations=parse_str_csv(args.planner_parameterizations),
            planner_num_samples=int(args.planner_num_samples),
            planner_iterations=int(args.planner_iterations),
            planner_elite_fraction=float(args.planner_elite_fraction),
            planner_return_topk=int(args.planner_return_topk),
            planner_noise_scale=float(args.planner_noise_scale),
            planner_min_std_scale=float(args.planner_min_std_scale),
            planner_std_decay=float(args.planner_std_decay),
            planner_basis_rank=int(args.planner_basis_rank),
            planner_seed=int(args.planner_seed),
            selection_mode=str(args.selection_mode),
            reference_compare_run_dir=str(args.reference_compare_run_dir)
            if args.reference_compare_run_dir is not None
            else None,
        )
    )
    print(out_dir)


if __name__ == "__main__":
    main()
