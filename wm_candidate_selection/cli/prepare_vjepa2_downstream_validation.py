"""Prepare vjepa2 downstream validation: command arguments and benchmark operation."""

from __future__ import annotations

import argparse
from pathlib import Path

from wm_candidate_selection.world_model.vjepa2_ac.validation_scope import (
    prepare_downstream_validation_bundle,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare training-only support and frozen validation artifacts"
    )
    parser.add_argument("--windows-pkl", type=Path, required=True)
    parser.add_argument("--episode-split-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = prepare_downstream_validation_bundle(
        windows_pkl=args.windows_pkl,
        episode_split_manifest=args.episode_split_manifest,
        output_dir=args.output_dir,
    )
    print(path)


if __name__ == "__main__":
    main()
