"""Numerical analysis of explicitly pinned EgoDex runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from wm_candidate_selection.cli.analyze_dexwm_canonical_helpers import (
    _load_csv,
    _load_jsonl,
    _markdown,
    _require_unique_ids,
    _selection_summary,
    _summarise_pair,
    _validate_guard,
)
from wm_candidate_selection.world_model.evaluation_contract import file_sha256

METRICS = (
    "translation_l2",
    "endpoint_translation_l2",
    "rotation_deg_mean",
    "velocity_l2",
    "acceleration_l2",
    "path_length_error",
    "straightness_error",
    "oversmoothing_gap",
    "turning_point_error",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate and analyse canonical DexWM B2/B3 paired chunk results"
    )
    parser.add_argument("--b1-run-dir", type=Path, required=True)
    parser.add_argument("--b2-run-dir", type=Path, required=True)
    parser.add_argument("--b3-run-dir", type=Path, required=True)
    parser.add_argument("--b2-comparison-dir", type=Path, required=True)
    parser.add_argument("--b3-comparison-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-windows", type=int, default=7607)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260706)
    parser.add_argument("--tie-epsilon", type=float, default=1e-09)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from wm_candidate_selection.world_model.evaluation_contract import resolve_candidate_pool_k

    pool_k = resolve_candidate_pool_k(
        _load_jsonl(args.b1_run_dir / "candidates.jsonl"), source=str(args.b1_run_dir)
    )
    expected = int(args.expected_windows)
    b2_guard = _validate_guard(args.b2_run_dir, branch="b2", expected=expected)
    b3_guard = _validate_guard(args.b3_run_dir, branch="b3", expected=expected)
    b1_decisions = _load_jsonl(args.b1_run_dir / "decisions.jsonl")
    b1_by_id = _require_unique_ids(b1_decisions, expected=expected, label="b1")
    candidate_sha256 = file_sha256(args.b1_run_dir / "candidates.jsonl")
    for branch, guard in (("b2", b2_guard), ("b3", b3_guard)):
        validation = guard["validation"]
        if str(validation.get("candidate_file_sha256")) != candidate_sha256:
            raise ValueError(f"{branch} candidate hash differs from frozen B1 pool")
        if Path(str(validation.get("candidate_run_dir"))).resolve() != args.b1_run_dir.resolve():
            raise ValueError(f"{branch} candidate run directory differs from B1")
    b2_csv_path = args.b2_comparison_dir / "per_window.csv"
    b3_csv_path = args.b3_comparison_dir / "per_window.csv"
    b2_rows = _load_csv(b2_csv_path)
    b3_rows = _load_csv(b3_csv_path)
    b2_by_id = _require_unique_ids(b2_rows, expected=expected, label="b2 comparison")
    b3_by_id = _require_unique_ids(b3_rows, expected=expected, label="b3 comparison")
    expected_ids = set(b1_by_id)
    if set(b2_by_id) != expected_ids or set(b3_by_id) != expected_ids:
        raise ValueError("B1/B2/B3 comparison ID sets differ")
    ordered_ids = sorted(expected_ids)
    ordered_b2 = [b2_by_id[window_id] for window_id in ordered_ids]
    ordered_b3 = [b3_by_id[window_id] for window_id in ordered_ids]
    b2_decisions_by_id = {str(row["window_id"]): row for row in b2_guard["decisions"]}
    b3_decisions_by_id = {str(row["window_id"]): row for row in b3_guard["decisions"]}
    comparisons = {
        "b2_vs_b1": _summarise_pair(
            ordered_b2,
            ordered_b2,
            baseline_prefix="baseline_selected",
            candidate_prefix="candidate_selected",
            tie_epsilon=float(args.tie_epsilon),
            bootstrap_replicates=int(args.bootstrap_replicates),
            bootstrap_seed=int(args.bootstrap_seed),
        ),
        "b3_vs_b1": _summarise_pair(
            ordered_b3,
            ordered_b3,
            baseline_prefix="baseline_selected",
            candidate_prefix="candidate_selected",
            tie_epsilon=float(args.tie_epsilon),
            bootstrap_replicates=int(args.bootstrap_replicates),
            bootstrap_seed=int(args.bootstrap_seed) + 10000,
        ),
        "b3_vs_b2": _summarise_pair(
            ordered_b2,
            ordered_b3,
            baseline_prefix="candidate_selected",
            candidate_prefix="candidate_selected",
            tie_epsilon=float(args.tie_epsilon),
            bootstrap_replicates=int(args.bootstrap_replicates),
            bootstrap_seed=int(args.bootstrap_seed) + 20000,
        ),
    }
    provenance_paths = [
        args.b1_run_dir / "candidates.jsonl",
        args.b1_run_dir / "decisions.jsonl",
        args.b2_run_dir / "decisions.jsonl",
        args.b2_run_dir / "manifest.json",
        args.b2_run_dir / "fair_evaluation_validation.json",
        args.b3_run_dir / "decisions.jsonl",
        args.b3_run_dir / "manifest.json",
        args.b3_run_dir / "fair_evaluation_validation.json",
        b2_csv_path,
        args.b2_comparison_dir / "manifest.json",
        b3_csv_path,
        args.b3_comparison_dir / "manifest.json",
    ]
    payload = {
        "schema_version": "wm_candidate_selection.dexwm_canonical_paired_analysis.v1",
        "expected_windows": expected,
        "tie_epsilon": float(args.tie_epsilon),
        "bootstrap_replicates": int(args.bootstrap_replicates),
        "bootstrap_seed": int(args.bootstrap_seed),
        "comparison_semantics": "candidate minus baseline; lower is better",
        "comparisons": comparisons,
        "selection": {
            "b2": _selection_summary(
                b2_guard["decisions"],
                allowed_sources={f"diffusion_transformer_{idx}" for idx in range(pool_k)},
                branch="b2",
            ),
            "b3": _selection_summary(
                b3_guard["decisions"],
                allowed_sources={f"diffusion_transformer_{idx}" for idx in range(1, pool_k)},
                branch="b3",
            ),
            "b2_b3_same_candidate_rate": float(
                np.mean(
                    [
                        b2_decisions_by_id[window_id]["selected_source"]
                        == b3_decisions_by_id[window_id]["selected_source"]
                        for window_id in ordered_ids
                    ]
                )
            ),
        },
        "integrity": {
            "status": "valid",
            "b1_b2_b3_window_ids_identical": True,
            "window_join_key": "window_id",
            "candidate_pool_sha256_identical": True,
            "support_role": "training_only",
            "support_task_scoped": False,
            "candidate_selection_uses_future_frames": False,
            "candidate_selection_uses_target_actions": False,
            "b2_allowed_candidate_indices": list(range(pool_k)),
            "b3_allowed_candidate_indices": list(range(1, pool_k)),
        },
        "provenance": {
            "b1_run_dir": str(args.b1_run_dir),
            "b2_run_dir": str(args.b2_run_dir),
            "b3_run_dir": str(args.b3_run_dir),
            "b2_comparison_dir": str(args.b2_comparison_dir),
            "b3_comparison_dir": str(args.b3_comparison_dir),
            "candidate_sha256": candidate_sha256,
            "b2_validation_status": b2_guard["validation"]["status"],
            "b3_validation_status": b3_guard["validation"]["status"],
            "files": {str(path): file_sha256(path) for path in provenance_paths},
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_json = args.output_dir / "paired_analysis.json"
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (args.output_dir / "paired_analysis.md").write_text(_markdown(payload), encoding="utf-8")
    print(output_json)


if __name__ == "__main__":
    main()
