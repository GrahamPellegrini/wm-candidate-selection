"""Score policy candidates with the LeWM rollout adapter."""

from __future__ import annotations

import argparse
from pathlib import Path

from wm_candidate_selection.utils.paths import BenchmarkPaths
from wm_candidate_selection.world_model.lewm.guard import LewmGuardConfig, run_policy_guard_lewm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run an offline LeWM guard comparison against the accepted policy_guard baseline"
        )
    )
    parser.add_argument("--split", type=str, default="train_part1")
    parser.add_argument("--baseline-run-dir", type=Path, default=None)
    parser.add_argument("--candidate-run-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--export-dir", type=Path, default=None)
    parser.add_argument("--pilot-dir", type=Path, default=None)
    parser.add_argument("--windows-pkl", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--window-ids-file", type=Path, default=None)
    parser.add_argument("--require-window-ids-file", action="store_true")
    parser.add_argument("--limit-windows", type=int, default=None)
    parser.add_argument("--single-window-index", type=int, default=None)
    parser.add_argument("--max-examples", type=int, default=12)
    parser.add_argument("--baseline-label", type=str, default="policy_guard")
    parser.add_argument("--candidate-label", type=str, default="policy_guard_lewm")
    parser.add_argument(
        "--mode",
        type=str,
        default="replay",
        help=(
            "LeWM branch mode: replay, planner, hybrid, direct, world_model, o"
            "r candidate_world_model"
        ),
    )
    parser.add_argument(
        "--override-margin",
        "--override-cost-advantage-threshold",
        dest="override_margin",
        type=float,
        default=0.0,
        help=(
            "Require LeWM cost advantage over the baseline-selected candidate "
            "to strictly exceed this threshold before overriding."
        ),
    )
    parser.add_argument("--planner-parameterization", type=str, default="support_mix")
    parser.add_argument("--planner-num-samples", type=int, default=64)
    parser.add_argument("--planner-iterations", type=int, default=3)
    parser.add_argument("--planner-elite-fraction", type=float, default=0.25)
    parser.add_argument("--planner-return-topk", type=int, default=4)
    parser.add_argument("--planner-noise-scale", type=float, default=0.05)
    parser.add_argument("--planner-min-std-scale", type=float, default=0.02)
    parser.add_argument("--planner-std-decay", type=float, default=0.7)
    parser.add_argument("--planner-basis-rank", type=int, default=4)
    parser.add_argument("--planner-seed", type=int, default=42)
    parser.add_argument("--deviation-penalty-weight", type=float, default=0.0)
    parser.add_argument("--support-penalty-weight", type=float, default=0.0)
    parser.add_argument("--rollout-prefix-steps", type=int, default=1)
    parser.add_argument("--rollout-discount", type=float, default=0.75)
    parser.add_argument(
        "--resume-dir", type=Path, default=None, help="Resume an existing run from this directory"
    )
    parser.add_argument(
        "--progress-every", type=int, default=500, help="Print progress every N windows"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = BenchmarkPaths.from_env()
    output_root = args.output_root or paths.runs_root / "egodex" / "policy_guard_lewm"
    out_dir = run_policy_guard_lewm(
        LewmGuardConfig(
            split=str(args.split),
            baseline_run_dir=str(args.baseline_run_dir)
            if args.baseline_run_dir is not None
            else None,
            candidate_run_dir=str(args.candidate_run_dir)
            if args.candidate_run_dir is not None
            else None,
            checkpoint_path=str(args.checkpoint_path) if args.checkpoint_path is not None else None,
            export_dir=str(args.export_dir) if args.export_dir is not None else None,
            pilot_dir=str(args.pilot_dir) if args.pilot_dir is not None else None,
            windows_pkl=str(args.windows_pkl) if args.windows_pkl is not None else None,
            output_root=str(output_root),
            window_ids_file=str(args.window_ids_file) if args.window_ids_file is not None else None,
            require_window_ids_file=bool(args.require_window_ids_file),
            limit_windows=args.limit_windows,
            single_window_index=args.single_window_index,
            max_examples=int(args.max_examples),
            baseline_label=str(args.baseline_label),
            candidate_label=str(args.candidate_label),
            mode=str(args.mode),
            override_margin=float(args.override_margin),
            planner_parameterization=str(args.planner_parameterization),
            planner_num_samples=int(args.planner_num_samples),
            planner_iterations=int(args.planner_iterations),
            planner_elite_fraction=float(args.planner_elite_fraction),
            planner_return_topk=int(args.planner_return_topk),
            planner_noise_scale=float(args.planner_noise_scale),
            planner_min_std_scale=float(args.planner_min_std_scale),
            planner_std_decay=float(args.planner_std_decay),
            planner_basis_rank=int(args.planner_basis_rank),
            planner_seed=int(args.planner_seed),
            deviation_penalty_weight=float(args.deviation_penalty_weight),
            support_penalty_weight=float(args.support_penalty_weight),
            rollout_prefix_steps=int(args.rollout_prefix_steps),
            rollout_discount=float(args.rollout_discount),
            resume_dir=str(args.resume_dir) if args.resume_dir is not None else None,
            progress_every=int(args.progress_every),
        )
    )
    print(out_dir)


if __name__ == "__main__":
    main()
