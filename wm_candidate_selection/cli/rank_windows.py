"""Summarize per-window ranking with a physical-episode clustered bootstrap."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-json", type=Path, required=True, help="Seed to saved run directory mapping"
    )
    parser.add_argument("--score-direction", choices=["lower", "higher"], default="lower")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261216)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        parser.error("bootstrap sample count must be positive")
    from wm_candidate_selection.evaluation.ranking import load_rows, summarize

    target_cache, window_cache = {}, {}
    rows, audits = {}, {}
    for seed, value in json.loads(args.runs_json.read_text()).items():
        path = Path(value)
        if not path.is_absolute():
            path = args.runs_json.resolve().parent / path
        rows[seed], counts, max_error = load_rows(
            path, target_cache, window_cache, score_direction=args.score_direction
        )
        audits[seed] = {"undefined_counts": counts, "max_selected_error_mismatch": max_error}
    result = summarize(rows, n_boot=args.bootstrap_samples, rng_seed=args.bootstrap_seed)
    result["audit"] = audits
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
