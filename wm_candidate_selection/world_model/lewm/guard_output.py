from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
import torch

from wm_candidate_selection.data.pipeline import load_windows
from wm_candidate_selection.evaluation.run_io import RunArtifacts as _GuardRunArtifacts
from wm_candidate_selection.policy.guard.chunk_metrics import (
    aggregate_chunk_metrics,
    flatten_metric_row,
    per_sample_chunk_metrics,
)
from wm_candidate_selection.policy.shared.common import json_ready
from wm_candidate_selection.policy.shared.data import (
    IndexedPolicyDataConfig,
    future_action_chunk_from_window,
)
from wm_candidate_selection.utils.timing import aggregate_window_timings
from wm_candidate_selection.world_model.lewm.artifacts import (
    WorkspaceArtifacts as _WorkspaceArtifacts,
)
from wm_candidate_selection.world_model.lewm.artifacts import (
    write_lewm_candidate_run as _write_lewm_candidate_run,
)
from wm_candidate_selection.world_model.lewm.guard_loop_config import LewmGuardAccumulators

if TYPE_CHECKING:
    from wm_candidate_selection.world_model.lewm.guard import LewmGuardConfig


def _windows_by_id(windows_pkl: Path) -> dict[str, Any]:
    return {
        f"{row.task}/{row.episode_id}/{int(row.t0)}": row for row in load_windows(str(windows_pkl))
    }


def _candidate_metrics_from_decisions(
    *,
    baseline: _GuardRunArtifacts,
    candidate: _GuardRunArtifacts,
    windows_pkl: Path,
    selected_window_ids: Sequence[str],
    obs_len: int,
    pred_len: int,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    windows = _windows_by_id(windows_pkl)
    action_keys = tuple(str(key) for key in baseline.manifest.get("action_keys", ()))
    if not action_keys:
        raise ValueError("Baseline manifest missing action_keys")
    cfg = IndexedPolicyDataConfig(
        windows_pkl=str(windows_pkl),
        observation_keys=action_keys,
        action_keys=action_keys,
        obs_len=int(obs_len),
        pred_len=int(pred_len),
    )
    rows: list[dict[str, Any]] = []
    aggregate_pairs: dict[str, list[float]] = {}
    for window_id in selected_window_ids:
        baseline_payload = baseline.decisions_by_window.get(window_id)
        candidate_payload = candidate.decisions_by_window.get(window_id)
        if baseline_payload is None or candidate_payload is None:
            continue
        window = windows.get(window_id)
        if window is None:
            continue
        candidate_chunk = np.asarray(
            candidate_payload.get("selected_action_chunk", ()), dtype=np.float32
        )
        baseline_chunk = np.asarray(
            baseline_payload.get("selected_action_chunk", ()), dtype=np.float32
        )
        if candidate_chunk.size == 0 or baseline_chunk.size == 0:
            continue
        _, tgt_tf = future_action_chunk_from_window(window, cfg)
        baseline_sample = aggregate_chunk_metrics(
            per_sample_chunk_metrics(baseline_chunk, tgt_tf, action_keys=action_keys)
        )
        candidate_sample = aggregate_chunk_metrics(
            per_sample_chunk_metrics(candidate_chunk, tgt_tf, action_keys=action_keys)
        )
        row: dict[str, Any] = {
            "row_type": "window_compare",
            "window_id": window_id,
            "task": str(window.task),
            "episode_id": str(window.episode_id),
            "t0": int(window.t0),
            "baseline_selected_source": str(baseline_payload.get("selected_source", "")),
            "candidate_selected_source": str(candidate_payload.get("selected_source", "")),
            "baseline_metric_selected_immediate_loss_total": float(
                baseline_payload.get("metrics", {}).get("selected_immediate_loss_total", np.nan)
            ),
            "candidate_metric_selected_immediate_loss_total": float(
                candidate_payload.get("metrics", {}).get("selected_immediate_loss_total", np.nan)
            ),
        }
        row.update(flatten_metric_row("baseline_selected", baseline_sample))
        row.update(flatten_metric_row("candidate_selected", candidate_sample))
        for metric in (
            "translation_l2",
            "rotation_deg_mean",
            "velocity_l2",
            "acceleration_l2",
            "straightness_error",
            "path_length_error",
            "turning_point_error",
            "oversmoothing_gap",
        ):
            row[f"delta_{metric}"] = float(
                row[f"candidate_selected_{metric}"] - row[f"baseline_selected_{metric}"]
            )
            aggregate_pairs.setdefault(f"baseline_selected_{metric}", []).append(
                float(row[f"baseline_selected_{metric}"])
            )
            aggregate_pairs.setdefault(f"candidate_selected_{metric}", []).append(
                float(row[f"candidate_selected_{metric}"])
            )
        rows.append(row)
    aggregate_rows = {
        key: float(np.mean(values)) if values else 0.0 for key, values in aggregate_pairs.items()
    }
    return rows, aggregate_rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(str(key))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def finalize_guard_outputs(
    *,
    output_dir: Path,
    timing_path: Path,
    timing_rows: Sequence[dict[str, float]],
    runtime_start: float,
    config: LewmGuardConfig,
    baseline: _GuardRunArtifacts,
    candidate: _GuardRunArtifacts | None,
    workspace: _WorkspaceArtifacts,
    windows_pkl: Path,
    obs_len: int,
    pred_len: int,
    alignment: Mapping[str, Any],
    raw_selected_window_ids: Sequence[str],
    selected_window_ids: Sequence[str],
    example_window_ids: Sequence[str],
    summary_rows: list[dict[str, Any]],
    comparison_summary: dict[str, Any],
    accumulators: LewmGuardAccumulators,
    world_model_only: bool,
    candidate_world_model: bool,
) -> Path:
    lewm_cost_summary = {
        "lewm_cost_window_count": 0,
        "lewm_cost_selected_beats_act_rate": 0.0,
        "lewm_cost_mean_act": 0.0,
        "lewm_cost_mean_selected": 0.0,
    }
    lewm_choice_summary = {
        "lewm_choice_window_count": 0,
        "lewm_choice_non_act_rate": 0.0,
        "lewm_choice_matches_baseline_rate": 0.0,
        "lewm_choice_beats_act_rate": 0.0,
        "lewm_choice_mean_best_cost": 0.0,
        "lewm_choice_mean_margin_over_baseline": 0.0,
    }
    lewm_chunk_summary = {
        "lewm_chunk_eval_window_count": 0,
        "lewm_chunk_translation_l2": 0.0,
        "lewm_chunk_rotation_deg_mean": 0.0,
        "lewm_chunk_beats_act_translation_rate": 0.0,
        "lewm_chunk_beats_baseline_translation_rate": 0.0,
        "lewm_chunk_beats_act_both_rate": 0.0,
        "lewm_chunk_beats_baseline_both_rate": 0.0,
    }
    if accumulators.act_costs:
        lewm_cost_summary = {
            "lewm_cost_window_count": int(len(accumulators.act_costs)),
            "lewm_cost_selected_beats_act_rate": float(
                accumulators.wins / max(len(accumulators.act_costs), 1)
            ),
            "lewm_cost_mean_act": float(np.mean(accumulators.act_costs)),
            "lewm_cost_mean_selected": float(np.mean(accumulators.selected_costs)),
        }
    if accumulators.best_costs:
        lewm_choice_summary = {
            "lewm_choice_window_count": int(len(accumulators.best_costs)),
            "lewm_choice_non_act_rate": float(
                accumulators.choice_non_act / max(len(accumulators.best_costs), 1)
            ),
            "lewm_choice_matches_baseline_rate": float(
                accumulators.choice_matches_baseline / max(len(accumulators.best_costs), 1)
            ),
            "lewm_choice_beats_act_rate": float(
                accumulators.choice_beats_act / max(len(accumulators.best_costs), 1)
            ),
            "lewm_choice_mean_best_cost": float(np.mean(accumulators.best_costs)),
            "lewm_choice_mean_margin_over_baseline": float(
                np.mean(accumulators.lewm_margin_over_baseline)
            )
            if accumulators.lewm_margin_over_baseline
            else 0.0,
            "lewm_override_count": int(accumulators.chosen_override_count),
            "lewm_override_rate": float(
                accumulators.chosen_override_count / max(len(accumulators.best_costs), 1)
            ),
        }
    if accumulators.lewm_metric_rows:
        lewm_translation = np.asarray(
            [row["translation_l2"] for row in accumulators.lewm_metric_rows], dtype=np.float64
        )
        act_translation = np.asarray(
            [row["translation_l2"] for row in accumulators.act_metric_rows], dtype=np.float64
        )
        baseline_translation = np.asarray(
            [row["translation_l2"] for row in accumulators.baseline_metric_rows], dtype=np.float64
        )
        lewm_rotation = np.asarray(
            [row["rotation_deg_mean"] for row in accumulators.lewm_metric_rows], dtype=np.float64
        )
        act_rotation = np.asarray(
            [row["rotation_deg_mean"] for row in accumulators.act_metric_rows], dtype=np.float64
        )
        baseline_rotation = np.asarray(
            [row["rotation_deg_mean"] for row in accumulators.baseline_metric_rows],
            dtype=np.float64,
        )
        lewm_chunk_summary = {
            "lewm_chunk_eval_window_count": int(len(accumulators.lewm_metric_rows)),
            "lewm_chunk_translation_l2": float(np.mean(lewm_translation)),
            "lewm_chunk_rotation_deg_mean": float(np.mean(lewm_rotation)),
            "lewm_chunk_beats_act_translation_rate": float(
                np.mean(lewm_translation < act_translation)
            ),
            "lewm_chunk_beats_baseline_translation_rate": float(
                np.mean(lewm_translation < baseline_translation)
            ),
            "lewm_chunk_beats_act_both_rate": float(
                np.mean((lewm_translation < act_translation) & (lewm_rotation < act_rotation))
            ),
            "lewm_chunk_beats_baseline_both_rate": float(
                np.mean(
                    (lewm_translation < baseline_translation) & (lewm_rotation < baseline_rotation)
                )
            ),
        }
    comparison_rows: list[dict[str, Any]] = []
    if candidate is not None and candidate.decisions_by_window:
        comparison_rows, compare_aggregate = _candidate_metrics_from_decisions(
            baseline=baseline,
            candidate=candidate,
            windows_pkl=windows_pkl,
            selected_window_ids=selected_window_ids,
            obs_len=obs_len,
            pred_len=pred_len,
        )
        comparison_summary.update(compare_aggregate)
        comparison_summary["comparison_mode"] = "decision_compare"
        comparison_summary["candidate_run_dir"] = str(candidate.run_dir)
        comparison_summary["candidate_act_selected_rate"] = float(
            candidate.metrics.get("act_selected_rate", 0.0)
        )
        comparison_summary["candidate_selected_immediate_loss_total"] = float(
            candidate.metrics.get("selected_immediate_loss_total", 0.0)
        )
        comparison_summary["candidate_selected_goal_l2"] = float(
            candidate.metrics.get("selected_goal_l2", 0.0)
        )
        comparison_summary["comparison_window_count"] = int(len(comparison_rows))
        summary_rows.append(
            {
                "row_type": "candidate_guard",
                "run_dir": str(candidate.run_dir),
                "selection_mode": str(candidate.manifest.get("selection_mode", "")),
                "candidate_source": str(candidate.manifest.get("candidate_source", "")),
                "act_selected_rate": float(candidate.metrics.get("act_selected_rate", 0.0)),
                "non_act_selected_rate": float(candidate.metrics.get("non_act_selected_rate", 0.0)),
                "selected_immediate_loss_total": float(
                    candidate.metrics.get("selected_immediate_loss_total", 0.0)
                ),
                "selected_goal_l2": float(candidate.metrics.get("selected_goal_l2", 0.0)),
                "candidate_count_mean": float(candidate.metrics.get("candidate_count_mean", 0.0)),
                "candidate_count_max": int(candidate.metrics.get("candidate_count_max", 0)),
                "num_windows": int(candidate.metrics.get("num_windows", 0)),
            }
        )
        summary_rows.extend(comparison_rows)
    else:
        comparison_summary["comparison_window_count"] = 0
    alignment_valid = bool(
        alignment["split_matches"]
        and alignment["action_keys_match"]
        and alignment["action_dim_matches"]
    )
    coverage_rate = float(len(selected_window_ids) / max(len(raw_selected_window_ids), 1))
    cost_arrays = [
        np.asarray(accumulators.act_costs, dtype=np.float64),
        np.asarray(accumulators.selected_costs, dtype=np.float64),
    ]
    finite_costs = all(bool(np.isfinite(arr).all()) for arr in cost_arrays if arr.size)
    lewm_contract_valid = bool(
        alignment_valid and coverage_rate > 0.0 and finite_costs and len(accumulators.act_costs) > 0
    )
    validation_payload = {
        "lewm_contract_valid": bool(lewm_contract_valid),
        "lewm_alignment_valid": bool(alignment_valid),
        "lewm_export_coverage_rate": coverage_rate,
        "lewm_costs_finite": bool(finite_costs),
        "lewm_validation_status": ("valid_contract" if lewm_contract_valid else "invalid_contract"),
        "lewm_validation_note": (
            "LeWM export/checkpoint/action contract passed; performance must "
            "still be interpreted from chunk and pairwise metrics."
            if lewm_contract_valid
            else "LeWM contract validation failed; do not claim this as a valid "
            "LeWM benchmark implementation."
        ),
    }
    runtime_seconds = float(time.time() - runtime_start)
    mode = str(config.mode)
    emitted_candidate_run_dir = _write_lewm_candidate_run(
        split=config.split,
        baseline=baseline,
        windows_pkl=windows_pkl,
        output_name=(
            "lewm_world_model_candidate"
            if world_model_only
            else "lewm_candidate_world_model_candidate"
            if candidate_world_model
            else "lewm_direct_candidate"
            if mode == "direct"
            else "lewm_planner_candidate"
            if mode == "planner"
            else "lewm_hybrid_candidate"
            if mode == "hybrid"
            else "lewm_candidate"
        ),
        emitted_rows=accumulators.emitted_candidate_rows,
        candidate_count_rows=accumulators.lewm_candidate_count_rows,
        selected_counts=accumulators.lewm_selected_counts,
        selection_mode=(
            "lewm_world_model_only_best_cost"
            if world_model_only
            else "lewm_candidate_world_model_best_cost"
            if candidate_world_model
            else "lewm_direct_best_cost"
            if mode == "direct"
            else "lewm_planner_thresholded_override"
            if mode == "planner" and float(config.override_margin) > 0.0
            else "lewm_planner_best_cost"
            if mode == "planner"
            else "lewm_hybrid_thresholded_override"
            if mode == "hybrid" and float(config.override_margin) > 0.0
            else "lewm_hybrid_best_cost"
            if mode == "hybrid"
            else "lewm_thresholded_override"
            if float(config.override_margin) > 0.0
            else "lewm_best_cost"
        ),
        pipeline_name=(
            "benchmark LeWM World-Model-Only Candidate"
            if world_model_only
            else "benchmark LeWM Candidate-World-Model Candidate"
            if candidate_world_model
            else "benchmark LeWM Direct Candidate"
            if mode == "direct"
            else "benchmark LeWM Planner Candidate"
            if mode == "planner"
            else "benchmark LeWM Hybrid Candidate"
            if mode == "hybrid"
            else "benchmark LeWM Candidate Replay"
        ),
        controller_family=(
            "world_model_only"
            if (world_model_only or candidate_world_model)
            else "policy_plus_world_model"
        ),
        evaluation_mode=(
            "lewm_world_model_control"
            if world_model_only
            else "lewm_candidate_world_model_control"
            if candidate_world_model
            else "lewm_offline_reranking"
        ),
        override_margin=float(config.override_margin),
        seed=int(getattr(config, "planner_seed", 0) or 0),
        runtime_seconds=runtime_seconds,
        validation=validation_payload,
    )
    rows_for_csv = (
        summary_rows
        + accumulators.lewm_cost_rows[: len(example_window_ids)]
        + accumulators.lewm_choice_rows[: len(example_window_ids)]
    )
    _write_csv(output_dir / "comparison.csv", rows_for_csv)
    metrics = {
        **comparison_summary,
        **lewm_cost_summary,
        **lewm_choice_summary,
        **lewm_chunk_summary,
        "baseline_act_selected_rate": float(baseline.metrics.get("act_selected_rate", 0.0)),
        "baseline_selected_immediate_loss_total": float(
            baseline.metrics.get("selected_immediate_loss_total", 0.0)
        ),
        "baseline_selected_goal_l2": float(baseline.metrics.get("selected_goal_l2", 0.0)),
        "baseline_non_act_selected_rate": float(baseline.metrics.get("non_act_selected_rate", 0.0)),
        "baseline_candidate_count_mean": float(baseline.metrics.get("candidate_count_mean", 0.0)),
        "lewm_num_episodes": int(workspace.export_manifest.get("num_episodes", 0)),
        "lewm_num_rows": int(workspace.export_manifest.get("num_rows", 0)),
        "lewm_action_dim": int(workspace.export_manifest.get("action_dim", 0)),
        "lewm_context_len": int(workspace.pilot_manifest.get("context_len", 0)),
        "lewm_planner_horizon": int(workspace.pilot_manifest.get("planner_horizon", 0)),
        "split_matches": bool(alignment["split_matches"]),
        "action_keys_match": bool(alignment["action_keys_match"]),
        "action_dim_matches": bool(alignment["action_dim_matches"]),
        "selected_window_count": int(len(selected_window_ids)),
        "requested_window_count": int(len(raw_selected_window_ids)),
        "export_covered_window_count": int(len(selected_window_ids)),
        "override_margin": float(config.override_margin),
        "mode": str(config.mode),
        "deviation_penalty_weight": float(config.deviation_penalty_weight),
        "support_penalty_weight": float(config.support_penalty_weight),
    }
    metrics.update(validation_payload)
    if comparison_rows:
        metrics["window_compare_count"] = int(len(comparison_rows))
    if emitted_candidate_run_dir is not None:
        metrics["emitted_candidate_run_dir"] = str(emitted_candidate_run_dir)
    metrics["runtime_seconds"] = runtime_seconds
    metrics["gpu_peak_memory_mb"] = (
        round(float(torch.cuda.max_memory_allocated()) / (1024**2), 1)
        if torch.cuda.is_available()
        else None
    )
    metrics["timing"] = aggregate_window_timings(timing_rows)
    manifest = {
        "schema_version": "wm_candidate_selection.policy_guard_lewm_manifest.v1",
        "stage_name": "policy_guard_lewm",
        "split": str(config.split),
        "baseline_label": str(config.baseline_label),
        "candidate_label": str(config.candidate_label),
        "mode": str(config.mode),
        "override_margin": float(config.override_margin),
        "deviation_penalty_weight": float(config.deviation_penalty_weight),
        "support_penalty_weight": float(config.support_penalty_weight),
        "comparison_mode": str(comparison_summary["comparison_mode"]),
        "baseline_run_dir": str(baseline.run_dir),
        "candidate_run_dir": (None if candidate is None else str(candidate.run_dir)),
        "export_dir": str(workspace.export_dir),
        "pilot_dir": str(workspace.pilot_dir),
        "windows_pkl": str(windows_pkl),
        "window_ids_file": (
            None if config.window_ids_file is None else str(config.window_ids_file)
        ),
        "require_window_ids_file": bool(config.require_window_ids_file),
        "obs_len": int(obs_len),
        "pred_len": int(pred_len),
        "selected_window_count": int(len(selected_window_ids)),
        "comparison_csv": str(output_dir / "comparison.csv"),
        "timing_path": str(timing_path),
        "metrics_path": str(output_dir / "metrics.json"),
        "emitted_candidate_run_dir": (
            None if emitted_candidate_run_dir is None else str(emitted_candidate_run_dir)
        ),
        "baseline_manifest": json_ready(baseline.manifest),
        "baseline_metrics": json_ready(baseline.metrics),
        "export_manifest": json_ready(workspace.export_manifest),
        "pilot_manifest": json_ready(workspace.pilot_manifest),
        "alignment": json_ready(alignment),
        "validation": {
            "lewm_contract_valid": bool(lewm_contract_valid),
            "alignment_valid": bool(alignment_valid),
            "export_coverage_rate": coverage_rate,
            "costs_finite": bool(finite_costs),
            "status": ("valid_contract" if lewm_contract_valid else "invalid_contract"),
        },
        "lewm_cost_rows": json_ready(
            accumulators.lewm_cost_rows[: min(len(example_window_ids), 64)]
        ),
        "lewm_choice_rows": json_ready(
            accumulators.lewm_choice_rows[: min(len(example_window_ids), 64)]
        ),
    }
    if candidate is not None:
        manifest["candidate_manifest"] = json_ready(candidate.manifest)
        manifest["candidate_metrics"] = json_ready(candidate.metrics)
        manifest["candidate_window_count"] = int(len(candidate.decisions_by_window))
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(
        "\n".join(
            [
                "# LeWM Guard Comparison",
                "",
                f"- baseline_run_dir: `{baseline.run_dir}`",
                f"- candidate_run_dir: `{candidate.run_dir if candidate is not None else None}`",
                f"- export_dir: `{workspace.export_dir}`",
                f"- pilot_dir: `{workspace.pilot_dir}`",
                f"- comparison_mode: `{comparison_summary['comparison_mode']}`",
                f"- mode: `{str(config.mode)}`",
                f"- deviation_penalty_weight: `{float(config.deviation_penalty_weight):.4f}`",
                f"- support_penalty_weight: `{float(config.support_penalty_weight):.4f}`",
                f"- split_matches: `{bool(alignment['split_matches'])}`",
                f"- action_keys_match: `{bool(alignment['action_keys_match'])}`",
                f"- action_dim_matches: `{bool(alignment['action_dim_matches'])}`",
                f"- lewm_contract_valid: `{bool(lewm_contract_valid)}`",
                f"- lewm_export_coverage_rate: `{coverage_rate:.4f}`",
                f"- lewm_costs_finite: `{bool(finite_costs)}`",
                f"- selected_window_count: `{int(len(selected_window_ids))}`",
                "- baseline_act_selected_rate: `"
                f"{float(baseline.metrics.get('act_selected_rate', 0.0)):.4f}`",
                "- baseline_selected_immediate_loss_total: `"
                f"{float(baseline.metrics.get('selected_immediate_loss_total', 0.0)):.6f}`",
                f"- lewm_num_episodes: `{int(workspace.export_manifest.get('num_episodes', 0))}`",
                f"- lewm_num_rows: `{int(workspace.export_manifest.get('num_rows', 0))}`",
                f"- lewm_action_dim: `{int(workspace.export_manifest.get('action_dim', 0))}`",
                f"- lewm_context_len: `{int(workspace.pilot_manifest.get('context_len', 0))}`",
                "- lewm_planner_horizon: `"
                f"{int(workspace.pilot_manifest.get('planner_horizon', 0))}`",
                f"- lewm_cost_window_count: `{int(lewm_cost_summary['lewm_cost_window_count'])}`",
                "- lewm_cost_selected_beats_act_rate: `"
                f"{float(lewm_cost_summary['lewm_cost_selected_beats_act_rate']):.4f}`",
                "- lewm_choice_window_count: `"
                f"{int(lewm_choice_summary['lewm_choice_window_count'])}`",
                "- lewm_choice_non_act_rate: `"
                f"{float(lewm_choice_summary['lewm_choice_non_act_rate']):.4f}`",
                "- lewm_choice_matches_baseline_rate: `"
                f"{float(lewm_choice_summary['lewm_choice_matches_baseline_rate']):.4f}`",
                "- lewm_choice_mean_margin_over_baseline: `"
                f"{float(lewm_choice_summary['lewm_choice_mean_margin_over_baseline']):.4f}`",
                "- lewm_override_count: `"
                f"{int(lewm_choice_summary.get('lewm_override_count', 0))}`",
                "- lewm_override_rate: `"
                f"{float(lewm_choice_summary.get('lewm_override_rate', 0.0)):.4f}`",
                "- lewm_chunk_eval_window_count: `"
                f"{int(lewm_chunk_summary['lewm_chunk_eval_window_count'])}`",
                "- lewm_chunk_beats_act_translation_rate: `"
                f"{float(lewm_chunk_summary['lewm_chunk_beats_act_translation_rate']):.4f}`",
                "- lewm_chunk_beats_baseline_translation_rate: `"
                f"{float(lewm_chunk_summary['lewm_chunk_beats_baseline_translation_rate']):.4f}`",
                "- lewm_chunk_beats_act_both_rate: `"
                f"{float(lewm_chunk_summary['lewm_chunk_beats_act_both_rate']):.4f}`",
                "- lewm_chunk_beats_baseline_both_rate: `"
                f"{float(lewm_chunk_summary['lewm_chunk_beats_baseline_both_rate']):.4f}`",
                "",
                "This stage is an additive offline comparison scaffold. It does "
                "not alter the current V-JEPA2 + action head guard path.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return output_dir
