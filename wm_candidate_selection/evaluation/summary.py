"""Numerical EgoDex summaries, merged from the approved reporting sources.

Missing values stay null rather than becoming zero. Metric names and units are
retained per run; position errors in metres cannot be pooled with normalized
policy losses or compared across different action representations.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping

from wm_candidate_selection.evaluation.run_io import load_json_file

METRICS = {
    "translation_l2": (
        "translation_l2",
        "selected_immediate_translation_l2",
        "lewm_chunk_translation_l2",
    ),
    "rotation_deg_mean": (
        "rotation_deg_mean",
        "selected_rotation_deg_mean",
        "lewm_chunk_rotation_deg_mean",
    ),
    "immediate_loss_total": ("loss_total", "selected_immediate_loss_total"),
    "candidate_count_mean": ("candidate_count_mean", "baseline_candidate_count_mean"),
    "runtime_seconds": ("runtime_seconds",),
}


def build_branch_summary(branch_runs: Mapping[str, str | Path]) -> list[dict[str, Any]]:
    """One row per pinned run, with its own metric and eligibility metadata."""
    rows = []
    for name, run_dir in sorted(branch_runs.items()):
        root = Path(run_dir)
        manifest = load_json_file(root / "manifest.json")
        metrics = load_json_file(root / "metrics.json")
        row = {"branch_key": name, "run_dir": str(root)}
        for key, aliases in METRICS.items():
            row[key] = next((metrics[a] for a in aliases if a in metrics), None)
        row["metric_units"] = metrics.get("metric_units", manifest.get("metric_units"))
        row["action_representation"] = manifest.get("action_representation")
        row["controller_family"] = metrics.get("controller_family", manifest.get("mode"))
        row["thesis_branch"] = manifest.get("thesis_branch")
        row["branch3_eligible"] = manifest.get("branch3_eligible")
        row["num_windows"] = metrics.get("num_windows")
        rows.append(row)
    return rows


def build_pairwise_summary(pairwise_runs: Mapping[str, str | Path]) -> list[dict[str, Any]]:
    """Keep the saved comparison's rates and counts without replacing run metrics."""
    rows = []
    for name, run_dir in sorted(pairwise_runs.items()):
        metrics = load_json_file(Path(run_dir) / "metrics.json")
        rows.append({"pairwise_key": name, "run_dir": str(run_dir), **metrics})
    return rows


def write_report_assets(*, branch_runs, output_dir, pairwise_runs=None) -> Path:
    """Write portable JSON and CSV only; no plots or historical saved results."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("branches", build_branch_summary(branch_runs)),
        ("pairwise", build_pairwise_summary(pairwise_runs or {})),
    ):
        (root / f"{name}.json").write_text(
            json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        fields = sorted({key for row in rows for key in row})
        with (root / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()}
                )
    return root
