"""Evaluate ACT predictions on indexed wrist-action windows."""

from __future__ import annotations

import argparse
from pathlib import Path

from wm_candidate_selection.policy.act.inference import ActInferenceConfig, run_act_inference
from wm_candidate_selection.utils.paths import BenchmarkPaths


def parse_args(
    *,
    description: str = "Run ACT-only branch-1 benchmark evaluation on fixed windows",
    default_evaluation_mode: str = "policy_only",
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--split", type=str, default="train_part1")
    parser.add_argument("--windows-pkl", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--eval-ratio", type=float, default=None)
    parser.add_argument("--sampler-seed", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=200)
    parser.add_argument("--limit-windows", type=int, default=None)
    parser.add_argument("--single-window-index", type=int, default=None)
    parser.add_argument("--window-ids-file", type=Path, default=None)
    parser.add_argument("--evaluation-mode", type=str, default=default_evaluation_mode)
    return parser.parse_args()


def main(
    *,
    description: str = "Run ACT-only branch-1 benchmark evaluation on fixed windows",
    default_evaluation_mode: str = "policy_only",
) -> None:
    args = parse_args(description=description, default_evaluation_mode=default_evaluation_mode)
    paths = BenchmarkPaths.from_env()
    output_root = args.output_root or paths.runs_root / "egodex" / "policy_eval"
    config = ActInferenceConfig(
        checkpoint_path=str(args.checkpoint_path),
        split=str(args.split),
        windows_pkl=str(args.windows_pkl) if args.windows_pkl is not None else None,
        batch_size=args.batch_size,
        num_workers=int(args.num_workers),
        device=str(args.device),
        output_root=str(output_root),
        eval_ratio=args.eval_ratio,
        sampler_seed=args.sampler_seed,
        seed=args.seed,
        max_eval_batches=args.max_eval_batches,
        limit_windows=args.limit_windows,
        single_window_index=args.single_window_index,
        window_ids_file=str(args.window_ids_file) if args.window_ids_file is not None else None,
        evaluation_mode=str(args.evaluation_mode),
    )
    out_dir = run_act_inference(config)
    print(out_dir)


if __name__ == "__main__":
    main()
