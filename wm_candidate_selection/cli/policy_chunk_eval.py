"""Policy chunk eval: command arguments and benchmark operation."""

from __future__ import annotations

import argparse
from pathlib import Path

from wm_candidate_selection.policy.guard.comparison import (
    PolicyChunkEvalConfig,
    run_policy_chunk_eval,
)
from wm_candidate_selection.utils.paths import BenchmarkPaths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare baseline-vs-candidate policy_guard runs on chunk-fidelity metrics"
    )
    parser.add_argument("--baseline-run-dir", type=Path, required=True)
    parser.add_argument("--candidate-run-dir", type=Path, required=True)
    parser.add_argument("--split", type=str, default="train_part1")
    parser.add_argument("--windows-pkl", type=Path, default=None)
    parser.add_argument("--window-ids-file", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--limit-windows", type=int, default=None)
    parser.add_argument("--single-window-index", type=int, default=None)
    parser.add_argument("--max-examples", type=int, default=12)
    parser.add_argument("--baseline-label", type=str, default="baseline")
    parser.add_argument("--candidate-label", type=str, default="candidate")
    parser.add_argument("--require-window-ids-file", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = BenchmarkPaths.from_env()
    output_root = args.output_root or paths.runs_root / "egodex" / "policy_chunk_compare"
    out_dir = run_policy_chunk_eval(
        PolicyChunkEvalConfig(
            baseline_run_dir=str(args.baseline_run_dir),
            candidate_run_dir=str(args.candidate_run_dir),
            split=str(args.split),
            windows_pkl=str(args.windows_pkl) if args.windows_pkl is not None else None,
            window_ids_file=str(args.window_ids_file) if args.window_ids_file is not None else None,
            output_root=str(output_root),
            limit_windows=args.limit_windows,
            single_window_index=args.single_window_index,
            max_examples=int(args.max_examples),
            baseline_label=str(args.baseline_label),
            candidate_label=str(args.candidate_label),
            require_window_ids_file=bool(args.require_window_ids_file),
        )
    )
    print(out_dir)


if __name__ == "__main__":
    main()
