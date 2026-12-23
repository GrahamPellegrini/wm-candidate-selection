"""Validate fair evaluation: command arguments and benchmark operation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wm_candidate_selection.evaluation.validation import (
    validate_causal_frozen_candidate_run,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate a causal frozen-candidate benchmark evaluation run"
    )
    parser.add_argument("--candidate-run-dir", type=Path, required=True)
    parser.add_argument("--guard-run-dir", type=Path, required=True)
    parser.add_argument("--branch", choices=["b2", "b3"], required=True)
    parser.add_argument("--expected-windows", type=int, default=7607)
    parser.add_argument("--expected-candidate-sha256", type=str, default=None)
    parser.add_argument(
        "--expected-candidate-source",
        choices=["diffusion_frozen", "policy_frozen"],
        default="diffusion_frozen",
    )
    parser.add_argument("--allow-transductive-support", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = validate_causal_frozen_candidate_run(
        candidate_run_dir=args.candidate_run_dir,
        guard_run_dir=args.guard_run_dir,
        branch=args.branch,
        expected_windows=int(args.expected_windows),
        require_training_support=not bool(args.allow_transductive_support),
        expected_candidate_sha256=args.expected_candidate_sha256,
        expected_candidate_source=args.expected_candidate_source,
    )
    payload = report.to_dict()
    rendered = json.dumps(payload, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if report.status != "valid":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
