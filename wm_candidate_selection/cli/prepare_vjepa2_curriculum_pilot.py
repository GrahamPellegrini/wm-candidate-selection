"""Prepare vjepa2 curriculum pilot: command arguments and benchmark operation."""

from __future__ import annotations

import argparse
from pathlib import Path

from wm_candidate_selection.policy.shared.common import parse_csv
from wm_candidate_selection.world_model.vjepa2_ac.curriculum import prepare_curriculum_pilot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare frozen V-JEPA2-AC A/B/C/D curriculum pilot"
    )
    parser.add_argument("--part1-windows-pkl", type=Path, required=True)
    parser.add_argument("--part1-2-windows-pkl", type=Path, required=True)
    parser.add_argument("--part1-2-3-windows-pkl", type=Path, required=True)
    parser.add_argument("--final-extraction-dir", type=Path, required=True)
    parser.add_argument("--episode-split-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--stage-exposure-items", type=int, default=100000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = tuple((int(item) for item in parse_csv(args.seeds, default=("42", "43", "44"))))
    path = prepare_curriculum_pilot(
        part1_windows_pkl=args.part1_windows_pkl,
        part1_2_windows_pkl=args.part1_2_windows_pkl,
        part1_2_3_windows_pkl=args.part1_2_3_windows_pkl,
        final_extraction_dir=args.final_extraction_dir,
        episode_split_manifest=args.episode_split_manifest,
        output_dir=args.output_dir,
        seeds=seeds,
        stage_exposure_items=int(args.stage_exposure_items),
    )
    print(path)


if __name__ == "__main__":
    main()
