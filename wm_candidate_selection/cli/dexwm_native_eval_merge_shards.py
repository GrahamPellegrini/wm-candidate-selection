"""Dexwm native eval merge shards: command arguments and benchmark operation."""

from __future__ import annotations

import argparse
from pathlib import Path

from wm_candidate_selection.world_model.dexwm.native_eval import merge_dexwm_native_shards


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge sharded native DexWM evaluation outputs")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--mode", type=str, choices=["hybrid", "world_model"], required=True)
    parser.add_argument("--dp-branch", type=str, choices=["b2", "b3"], default=None)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--remove-shards", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = merge_dexwm_native_shards(
        output_root=args.output_root,
        split=str(args.split),
        mode=str(args.mode),
        dp_branch=args.dp_branch,
        num_shards=int(args.num_shards),
        remove_shards=bool(args.remove_shards),
    )
    print(out)


if __name__ == "__main__":
    main()
