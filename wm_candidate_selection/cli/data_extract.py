"""Inspect legacy extraction caches; unimplemented extraction routes raise explicitly."""

from __future__ import annotations

import argparse
from pathlib import Path

from wm_candidate_selection.cli.common import ArgumentParser
from wm_candidate_selection.data.extractor import DataExtractor
from wm_candidate_selection.utils.paths import BenchmarkPaths


def parse_args() -> argparse.Namespace:
    parser = ArgumentParser(
        description="Extract features from indexed windows for efficient training"
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="egodex_1",
        help="Dataset identifier (egodex_1, egodex_1_2, other EgoDex training parts)",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="dexwm",
        choices=["dexwm", "vjepa2_ac", "vjepa2_no_ac"],
        help="Which model this extraction is for (determines output path)",
    )
    parser.add_argument(
        "--windows_pkl",
        type=Path,
        default=None,
        help="Path to windows.pkl (auto-resolved from index if not provided)",
    )
    parser.add_argument(
        "--extraction_type",
        type=str,
        choices=["pixels", "dexwm_keypoints", "lewm_episodes", "vjepa2_embeddings"],
        default="dexwm_keypoints",
        help="Type of extraction to perform",
    )
    parser.add_argument(
        "--force", action="store_true", help="Force re-extraction even if it exists"
    )
    parser.add_argument(
        "--check_only",
        action="store_true",
        help="Only check if extraction exists, don't run extraction",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = BenchmarkPaths.from_env()
    if args.windows_pkl is None:
        args.windows_pkl = paths.index_dir(args.dataset_name) / "windows_obs16_pred16_s128.pkl"
    output_root = paths.extraction_dir(args.model_type, args.dataset_name)
    output_root.mkdir(parents=True, exist_ok=True)
    print("Data Extraction Setup")
    print("====================")
    print(f"Model: {args.model_type}")
    print(f"Dataset: {args.dataset_name}")
    print(f"Type: {args.extraction_type}")
    print(f"Windows: {args.windows_pkl}")
    print(f"Output: {output_root}")
    print()
    extractor = DataExtractor(args.extraction_type, output_root)
    exists = extractor.extraction_exists(args.dataset_name)
    print(f"Extraction exists: {exists}")
    if args.check_only:
        if exists:
            print("✓ Extraction is ready for training")
            extraction_dir = extractor.extraction_dir(args.dataset_name)
            print(f"Location: {extraction_dir}")
        else:
            print("✗ Extraction not found. Run without --check_only to extract.")
        return
    if exists and (not args.force):
        print("✓ Using cached extraction (use --force to re-extract)")
        extraction_dir = extractor.extraction_dir(args.dataset_name)
        print(f"Location: {extraction_dir}")
        return
    print()
    print(f"Starting extraction ({args.extraction_type})...")
    output_path = extractor.extract(args.dataset_name, args.windows_pkl, force=args.force)
    print("✓ Extraction complete")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
