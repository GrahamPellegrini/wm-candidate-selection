"""Read validated convergence cells and emit numerical summaries without plots."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from wm_candidate_selection.evaluation.convergence import (
        find_elbow_point,
        load_convergence_results,
    )

    points = load_convergence_results(args.model, args.root)
    elbow = find_elbow_point(points) if points else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"points": [asdict(point) for point in points], "elbow": elbow},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(args.output)


if __name__ == "__main__":
    main()
