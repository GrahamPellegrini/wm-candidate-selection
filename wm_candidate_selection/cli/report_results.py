"""Write numerical branch/pair summaries from explicitly pinned run directories."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-json",
        type=Path,
        required=True,
        help="Object with branch_runs and optional pairwise_runs mappings",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    from wm_candidate_selection.evaluation.summary import write_report_assets

    values = json.loads(args.runs_json.read_text())
    for group in ("branch_runs", "pairwise_runs"):
        values[group] = {
            key: str(
                Path(value)
                if Path(value).is_absolute()
                else args.runs_json.resolve().parent / value
            )
            for key, value in values.get(group, {}).items()
        }
    print(write_report_assets(**values, output_dir=args.output_dir))


if __name__ == "__main__":
    main()
