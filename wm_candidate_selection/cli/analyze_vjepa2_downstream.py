"""Numerical analysis of explicitly pinned EgoDex runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from wm_candidate_selection.cli.analyze_vjepa2_downstream_helpers import (
    _aggregate_seed_rows,
    _load_jsonl,
    _markdown,
    _pinned_complete,
    _read_ids,
    _summarise_rows,
)
from wm_candidate_selection.world_model.evaluation_contract import file_sha256

METRICS = {
    "translation_l2": "selected_immediate_translation_l2",
    "endpoint_translation_l2": "selected_immediate_endpoint_translation_l2",
    "rotation_deg_mean": "selected_immediate_rotation_deg_mean",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyse validation-only V-JEPA2-AC B2/B3 curriculum results"
    )
    parser.add_argument("--pilot-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--tie-epsilon", type=float, default=1e-09)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pilot_root = Path(args.pilot_root)
    bundle_path = pilot_root / "downstream" / "downstream_validation_bundle.json"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    expected_windows = int(bundle["num_validation_windows"])
    validation_ids = _read_ids(Path(bundle["validation_window_ids_file"]))
    pilot_spec = json.loads((pilot_root / "pilot_spec.json").read_text(encoding="utf-8"))
    stratum_by_episode: dict[str, str] = {}
    for stage in (1, 2, 3):
        path = Path(pilot_spec["allowlists"][f"validation_stage{stage}"]["path"])
        for episode_id in _read_ids(path):
            stratum_by_episode[episode_id] = f"part{stage}"
    b1_dir = _pinned_complete(pilot_root / "downstream" / "b1_diffusion", expected_windows)
    b1_manifest = json.loads((b1_dir / "manifest.json").read_text(encoding="utf-8"))
    b1_rows = _load_jsonl(b1_dir / "decisions.jsonl")
    b1_by_id = {str(row["window_id"]): row for row in b1_rows}
    candidate_hash = file_sha256(b1_dir / "candidates.jsonl")
    from wm_candidate_selection.world_model.evaluation_contract import resolve_candidate_pool_k

    pool_k = resolve_candidate_pool_k(_load_jsonl(b1_dir / "candidates.jsonl"), source=str(b1_dir))
    provenance_errors: list[str] = []
    if [str(row["window_id"]) for row in b1_rows] != validation_ids:
        provenance_errors.append("B1 decision order differs from frozen validation IDs")
    if not bool(b1_manifest.get("validation_only")):
        provenance_errors.append("B1 manifest does not declare validation_only=true")
    if float(b1_manifest.get("candidate_count_mean", 0.0)) != float(pool_k):
        provenance_errors.append("B1 does not contain a consistent candidate pool")
    summary: list[dict[str, Any]] = []
    run_artifacts: list[dict[str, Any]] = []
    comparison_rows: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for condition in ("A", "B", "C", "D"):
        for seed in (42, 43, 44):
            for branch in ("b2", "b3"):
                run_dir = _pinned_complete(
                    pilot_root
                    / "downstream"
                    / "guards"
                    / f"condition_{condition}"
                    / f"seed_{seed}"
                    / branch,
                    expected_windows,
                )
                manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
                rows = _load_jsonl(run_dir / "decisions.jsonl")
                row_ids = [str(row["window_id"]) for row in rows]
                if row_ids != validation_ids:
                    provenance_errors.append(
                        f"{condition}/{seed}/{branch}: decision order mismatch"
                    )
                expected_candidates = float(pool_k) if branch == "b2" else float(pool_k - 1)
                checks = {
                    "validation_only": bool(manifest.get("validation_only")),
                    "training_support": manifest.get("support_split_role") == "training_only",
                    "zero_overlap": manifest.get("support_evaluation_episode_overlap_count") == 0,
                    "global_retrieval": manifest.get("retrieval_scope") == "global",
                    "candidate_hash": manifest.get("diffusion_candidates_sha256") == candidate_hash,
                    "candidate_count": float(manifest.get("candidate_count_mean", 0.0))
                    == expected_candidates,
                }
                for name, passed in checks.items():
                    if not passed:
                        provenance_errors.append(f"{condition}/{seed}/{branch}: failed {name}")
                run_artifacts.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        "branch": branch,
                        "run_dir": str(run_dir),
                        "manifest_sha256": file_sha256(run_dir / "manifest.json"),
                        "decisions_sha256": file_sha256(run_dir / "decisions.jsonl"),
                    }
                )
                joined: list[dict[str, Any]] = []
                for row in rows:
                    window_id = str(row["window_id"])
                    baseline_row = b1_by_id[window_id]
                    meta = row.get("meta", {})
                    episode_key = f"{meta.get('task', '')}/{meta.get('episode_id', '')}"
                    item = {
                        "condition": condition,
                        "seed": seed,
                        "branch": branch,
                        "window_id": window_id,
                        "episode_key": episode_key,
                        "task": str(meta.get("task", "")),
                        "stratum": stratum_by_episode[episode_key],
                        "selected_source": str(row.get("selected_source", "")),
                    }
                    for metric, key in METRICS.items():
                        item[f"baseline_{metric}"] = float(baseline_row["metrics"][key])
                        item[f"candidate_{metric}"] = float(row["metrics"][key])
                    joined.append(item)
                if condition in {"A", "B", "C"}:
                    comparison_rows[condition, seed, branch] = joined
                for stratum in ("all", "part1", "part2", "part3"):
                    stratum_rows = (
                        joined
                        if stratum == "all"
                        else [row for row in joined if row["stratum"] == stratum]
                    )
                    summary.append(
                        {
                            "condition": condition,
                            "seed": seed,
                            "branch": branch,
                            "stratum": stratum,
                            "metrics": _summarise_rows(
                                stratum_rows,
                                tie_epsilon=float(args.tie_epsilon),
                                bootstrap_replicates=int(args.bootstrap_replicates),
                                bootstrap_seed=seed * 100
                                + ord(condition)
                                + (0 if branch == "b2" else 10)
                                + len(summary),
                            ),
                        }
                    )
    seed_summary = summary
    summary = []
    for condition in ("A", "B", "C", "D"):
        for branch in ("b2", "b3"):
            for stratum in ("all", "part1", "part2", "part3"):
                rows = [
                    row
                    for row in seed_summary
                    if row["condition"] == condition
                    and row["branch"] == branch
                    and (row["stratum"] == stratum)
                ]
                summary.append(
                    {
                        "condition": condition,
                        "branch": branch,
                        "stratum": stratum,
                        "seeds": 3,
                        "windows_per_seed": rows[0]["metrics"]["windows"],
                        "metrics": _aggregate_seed_rows(rows),
                    }
                )
    pairwise_seed_summary: list[dict[str, Any]] = []
    comparisons = (("C_vs_A", "A", "C"), ("C_vs_B", "B", "C"))
    for comparison, baseline_condition, candidate_condition in comparisons:
        for seed in (42, 43, 44):
            for branch in ("b2", "b3"):
                baseline_rows = comparison_rows[baseline_condition, seed, branch]
                candidate_by_id = {
                    row["window_id"]: row
                    for row in comparison_rows[candidate_condition, seed, branch]
                }
                paired_rows: list[dict[str, Any]] = []
                for baseline_row in baseline_rows:
                    candidate_row = candidate_by_id[baseline_row["window_id"]]
                    item = {
                        "episode_key": baseline_row["episode_key"],
                        "task": baseline_row["task"],
                        "stratum": baseline_row["stratum"],
                    }
                    for metric in METRICS:
                        item[f"baseline_{metric}"] = baseline_row[f"candidate_{metric}"]
                        item[f"candidate_{metric}"] = candidate_row[f"candidate_{metric}"]
                    paired_rows.append(item)
                for stratum in ("all", "part1", "part2", "part3"):
                    stratum_rows = (
                        paired_rows
                        if stratum == "all"
                        else [row for row in paired_rows if row["stratum"] == stratum]
                    )
                    pairwise_seed_summary.append(
                        {
                            "comparison": comparison,
                            "baseline_condition": baseline_condition,
                            "candidate_condition": candidate_condition,
                            "seed": seed,
                            "branch": branch,
                            "stratum": stratum,
                            "metrics": _summarise_rows(
                                stratum_rows,
                                tie_epsilon=float(args.tie_epsilon),
                                bootstrap_replicates=int(args.bootstrap_replicates),
                                bootstrap_seed=seed * 1000
                                + (0 if branch == "b2" else 100)
                                + len(pairwise_seed_summary),
                            ),
                        }
                    )
    pairwise_summary: list[dict[str, Any]] = []
    for comparison, baseline_condition, candidate_condition in comparisons:
        for branch in ("b2", "b3"):
            for stratum in ("all", "part1", "part2", "part3"):
                rows = [
                    row
                    for row in pairwise_seed_summary
                    if row["comparison"] == comparison
                    and row["branch"] == branch
                    and (row["stratum"] == stratum)
                ]
                pairwise_summary.append(
                    {
                        "comparison": comparison,
                        "baseline_condition": baseline_condition,
                        "candidate_condition": candidate_condition,
                        "branch": branch,
                        "stratum": stratum,
                        "seeds": 3,
                        "windows_per_seed": rows[0]["metrics"]["windows"],
                        "metrics": _aggregate_seed_rows(rows),
                    }
                )
    payload = {
        "schema_version": "wm_candidate_selection.vjepa2_ac_downstream_analysis.v2",
        "scope": "training-derived validation only; canonical test not used",
        "bundle": str(bundle_path),
        "bundle_sha256": file_sha256(bundle_path),
        "b1_run_dir": str(b1_dir),
        "b1_candidates_sha256": candidate_hash,
        "expected_windows": expected_windows,
        "provenance_status": "valid" if not provenance_errors else "invalid",
        "provenance_errors": provenance_errors,
        "run_artifacts": run_artifacts,
        "seed_summary": seed_summary,
        "summary": summary,
        "pairwise_seed_summary": pairwise_seed_summary,
        "pairwise_summary": pairwise_summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "downstream_validation_analysis.json"
    markdown_path = args.output_dir / "downstream_validation_analysis.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    markdown_path.write_text(
        _markdown(summary, pairwise_summary, provenance_errors), encoding="utf-8"
    )
    if provenance_errors:
        raise RuntimeError(f"Downstream analysis has {len(provenance_errors)} provenance errors")
    print(json_path)
    print(markdown_path)


if __name__ == "__main__":
    main()
