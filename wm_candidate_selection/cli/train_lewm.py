"""Run or prepare the retained LeWM training wrapper from explicit configuration."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-json", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    from wm_candidate_selection.cli.lewm_train_pilot import LeWMTrainingConfig, run_lewm_training

    values = json.loads(args.config_json.read_text())
    for key in (
        "export_dir",
        "output_root",
        "stable_repo_dir",
        "repo_dir",
        "stable_pretraining_repo_dir",
    ):
        path = Path(values[key]).expanduser()
        values[key] = path if path.is_absolute() else args.config_json.resolve().parent / path
    print(run_lewm_training(LeWMTrainingConfig(**values), prepare_only=args.prepare_only))


if __name__ == "__main__":
    main()
