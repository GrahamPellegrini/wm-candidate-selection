"""Dexwm validate artifacts: command arguments and benchmark operation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wm_candidate_selection.world_model.dexwm.artifacts import (
    validate_dexwm_features,
    validate_dexwm_frames,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fail-closed validation for canonical DexWM extractions"
    )
    parser.add_argument("kind", choices=("frames", "features"))
    parser.add_argument("--extraction-dir", type=Path, required=True)
    parser.add_argument("--expected-windows", type=int, default=100000)
    parser.add_argument("--expected-source-parts", type=str, default="")
    parser.add_argument("--expected-selection-sha256", type=str, default=None)
    parser.add_argument("--phase2-frames-dir", type=Path, default=None)
    parser.add_argument("--require-wrist-se3", action="store_true")
    parser.add_argument("--full-token-scan", action="store_true")
    parser.add_argument("--allow-unaugmented-features", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.kind == "frames":
        result = validate_dexwm_frames(
            args.extraction_dir,
            expected_windows=args.expected_windows,
            expected_source_parts={
                item.strip() for item in args.expected_source_parts.split(",") if item.strip()
            },
            expected_selection_sha256=args.expected_selection_sha256,
        )
    else:
        result = validate_dexwm_features(
            args.extraction_dir,
            expected_windows=args.expected_windows,
            require_wrist_se3=args.require_wrist_se3,
            require_native_augmentation=not args.allow_unaugmented_features,
            expected_selection_sha256=args.expected_selection_sha256,
            phase2_frames_dir=args.phase2_frames_dir,
            full_token_scan=args.full_token_scan,
        )
    text = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
