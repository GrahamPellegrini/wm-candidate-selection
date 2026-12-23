"""Validate frozen candidates: command arguments and benchmark operation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wm_candidate_selection.world_model.evaluation_contract import file_sha256
from wm_candidate_selection.world_model.vjepa2_ac.guard_utils import load_frozen_candidate_pool


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a frozen candidate artifact")
    parser.add_argument("--candidate-run-dir", type=Path, required=True)
    parser.add_argument("--expected-windows", type=int, required=True)
    parser.add_argument("--family", choices=["act_policy", "diffusion_policy"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    pool = load_frozen_candidate_pool(args.candidate_run_dir)
    if len(pool) != int(args.expected_windows):
        raise SystemExit(
            f"Candidate artifact has {len(pool)} windows; expected {args.expected_windows}"
        )
    pool_sizes = {len(candidates) for candidates in pool.values()}
    if len(pool_sizes) != 1 or next(iter(pool_sizes)) < 1:
        raise SystemExit("Candidate pool must be nonempty with a consistent K")
    pool_k = next(iter(pool_sizes))
    expected_sources = (
        ["act", *[f"act_prior_{i}" for i in range(1, pool_k)]]
        if args.family == "act_policy"
        else None
    )
    shapes: set[tuple[int, ...]] = set()
    for window_id, candidates in pool.items():
        sources = [source for source, _, _ in candidates]
        if expected_sources is not None and sources != expected_sources:
            raise SystemExit(f"Invalid candidate source order for {window_id}: {sources}")
        shapes.update((tuple(chunk.shape) for _, _, chunk in candidates))
    if shapes != {(16, 18)}:
        raise SystemExit(f"Candidate artifact has unexpected chunk shapes: {sorted(shapes)}")
    candidate_path = args.candidate_run_dir / "candidates.jsonl"
    candidate_sha256 = file_sha256(candidate_path)
    if args.family == "act_policy":
        manifest_path = args.candidate_run_dir / "manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"Missing ACT candidate manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        required = {
            "policy": "act",
            "scorer": "none",
            "selection_mode": "policy_only",
            "candidate_source": "policy_generated_seeded",
            "seed": args.seed,
            "num_policy_candidates": pool_k,
            "num_windows": int(args.expected_windows),
            "candidates_sha256": candidate_sha256,
        }
        mismatches = {
            key: (manifest.get(key), expected)
            for key, expected in required.items()
            if manifest.get(key) != expected
        }
        for hash_field in ("checkpoint_sha256", "windows_pkl_sha256"):
            value = str(manifest.get(hash_field, ""))
            if len(value) != 64:
                mismatches[hash_field] = (value, "64-character SHA-256")
        if mismatches:
            raise SystemExit(f"ACT candidate manifest contract mismatch: {mismatches}")
    print(
        json.dumps(
            {
                "status": "valid",
                "windows": len(pool),
                "candidate_shape": [16, 18],
                "sha256": candidate_sha256,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
