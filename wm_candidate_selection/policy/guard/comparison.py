from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from wm_candidate_selection.evaluation.run_io import load_run_artifacts
from wm_candidate_selection.policy.guard.chunk_metrics import (
    action_chunk_to_tf,
    aggregate_chunk_metrics,
    chunk_metrics_for_checkpoint_selection,
    flatten_metric_row,
    per_sample_chunk_metrics,
)
from wm_candidate_selection.policy.guard.comparison_config import PolicyChunkEvalConfig
from wm_candidate_selection.policy.guard.comparison_utils import (
    aggregate_prefixed,
    comparison_output_dir,
    compose_eval_rows,
    example_payloads,
    metric_or_default,
    rank_examples,
    resolve_action_keys,
    resolve_window_shape,
    resolve_windows_pkl,
    target_chunk_for_window,
    win_rate,
    windows_map,
    write_csv,
)
from wm_candidate_selection.policy.shared.common import json_ready
from wm_candidate_selection.policy.shared.data import IndexedPolicyDataConfig

__all__ = [
    "PolicyChunkEvalConfig",
    "run_policy_chunk_eval",
]


def _window_meta(
    window_id: str, baseline_row: dict[str, Any], candidate_row: dict[str, Any]
) -> dict[str, Any]:
    task = ""
    episode_id = ""
    t0: int | None = None
    for row in (candidate_row, baseline_row):
        meta = row.get("meta") or {}
        task = task or str(meta.get("task", ""))
        episode_id = episode_id or str(meta.get("episode_id", ""))
        if t0 is None and meta.get("t0") is not None:
            t0 = int(meta["t0"])
    parts = str(window_id).rsplit("/", 2)
    if len(parts) == 3:
        task = task or parts[0]
        episode_id = episode_id or parts[1]
        if t0 is None:
            t0 = int(parts[2])
    return {"task": task, "episode_id": episode_id, "t0": int(t0 or 0)}


def run_policy_chunk_eval(config: PolicyChunkEvalConfig) -> Path:
    baseline = load_run_artifacts(Path(str(config.baseline_run_dir)))
    candidate = load_run_artifacts(Path(str(config.candidate_run_dir)))
    action_keys = resolve_action_keys(baseline, candidate)
    windows_pkl = resolve_windows_pkl(config, baseline, candidate)
    obs_len, pred_len = resolve_window_shape(baseline, candidate, windows_pkl)
    windows_by_id = windows_map(windows_pkl)
    indexed_cfg = IndexedPolicyDataConfig(
        windows_pkl=str(windows_pkl),
        observation_keys=tuple(str(key) for key in action_keys),
        action_keys=tuple(str(key) for key in action_keys),
        obs_len=int(obs_len),
        pred_len=int(pred_len),
    )
    window_ids = compose_eval_rows(config, baseline, candidate)

    rows: list[dict[str, Any]] = []
    for window_id in window_ids:
        baseline_row = baseline.decisions_by_window[str(window_id)]
        candidate_row = candidate.decisions_by_window[str(window_id)]
        meta = _window_meta(str(window_id), baseline_row, candidate_row)
        target_chunk = target_chunk_for_window(
            str(window_id),
            windows_by_id=windows_by_id,
            indexed_cfg=indexed_cfg,
        )
        target_tf = (
            action_chunk_to_tf(target_chunk, action_keys=action_keys).squeeze(0).detach().cpu()
        )

        metrics: dict[str, Any] = {
            "window_id": str(window_id),
            "task": str(meta["task"]),
            "episode_id": str(meta["episode_id"]),
            "t0": int(meta["t0"]),
            "selected_source": str(candidate_row["selected_source"]),
            "baseline_selected_source": str(baseline_row["selected_source"]),
            "candidate_selected_source": str(candidate_row["selected_source"]),
        }
        metric_sources = {
            "baseline_act": np.asarray(baseline_row["act_action_chunk"], dtype=np.float32),
            "baseline_selected": np.asarray(
                baseline_row["selected_action_chunk"], dtype=np.float32
            ),
            "candidate_act": np.asarray(candidate_row["act_action_chunk"], dtype=np.float32),
            "candidate_selected": np.asarray(
                candidate_row["selected_action_chunk"], dtype=np.float32
            ),
        }
        for prefix, action_chunk in metric_sources.items():
            sample = per_sample_chunk_metrics(action_chunk, target_tf, action_keys=action_keys)
            summary = aggregate_chunk_metrics(sample)
            metrics.update(flatten_metric_row(prefix, summary))
        metrics["baseline_goal_l2"] = float(baseline_row["metrics"]["selected_goal_l2"])
        metrics["candidate_goal_l2"] = float(candidate_row["metrics"]["selected_goal_l2"])
        metrics["baseline_immediate_loss_total"] = float(
            baseline_row["metrics"]["selected_immediate_loss_total"]
        )
        metrics["candidate_immediate_loss_total"] = float(
            candidate_row["metrics"]["selected_immediate_loss_total"]
        )
        metrics["baseline_act_goal_l2"] = float(baseline_row["metrics"]["act_goal_l2"])
        metrics["candidate_act_goal_l2"] = float(candidate_row["metrics"]["act_goal_l2"])
        metrics["baseline_act_immediate_loss_total"] = float(
            baseline_row["metrics"]["act_immediate_loss_total"]
        )
        metrics["candidate_act_immediate_loss_total"] = float(
            candidate_row["metrics"]["act_immediate_loss_total"]
        )
        rows.append(metrics)

    if not rows:
        raise RuntimeError("Policy chunk evaluation produced no rows")

    tracked = [
        "translation_l2",
        "endpoint_translation_l2",
        "rotation_deg_mean",
        "velocity_l2",
        "acceleration_l2",
        "path_length_error",
        "straightness_error",
        "oversmoothing_gap",
        "turning_point_error",
        "turning_point_missing",
    ]
    summary = {
        "schema_version": "wm_candidate_selection.policy_chunk_eval_metrics.v1",
        "num_windows": int(len(rows)),
        "baseline_run_dir": str(baseline.run_dir),
        "candidate_run_dir": str(candidate.run_dir),
        "baseline_controller_family": str(baseline.manifest.get("controller_family", "")),
        "candidate_controller_family": str(candidate.manifest.get("controller_family", "")),
        "baseline_runtime_seconds": metric_or_default(baseline.metrics, "runtime_seconds"),
        "candidate_runtime_seconds": metric_or_default(candidate.metrics, "runtime_seconds"),
        "baseline_candidate_count_mean": metric_or_default(
            baseline.metrics, "candidate_count_mean"
        ),
        "candidate_candidate_count_mean": metric_or_default(
            candidate.metrics, "candidate_count_mean"
        ),
        "baseline_candidate_count_max": metric_or_default(baseline.metrics, "candidate_count_max"),
        "candidate_candidate_count_max": metric_or_default(
            candidate.metrics, "candidate_count_max"
        ),
    }
    summary.update(aggregate_prefixed(rows, "baseline_selected", tracked))
    summary.update(aggregate_prefixed(rows, "candidate_selected", tracked))
    summary.update(aggregate_prefixed(rows, "baseline_act", tracked))
    summary.update(aggregate_prefixed(rows, "candidate_act", tracked))
    summary["candidate_beats_baseline_translation_rate"] = win_rate(
        rows, "candidate_selected_translation_l2", "baseline_selected_translation_l2"
    )
    summary["candidate_beats_baseline_rotation_rate"] = win_rate(
        rows, "candidate_selected_rotation_deg_mean", "baseline_selected_rotation_deg_mean"
    )
    summary["candidate_beats_baseline_velocity_rate"] = win_rate(
        rows, "candidate_selected_velocity_l2", "baseline_selected_velocity_l2"
    )
    summary["candidate_beats_baseline_acceleration_rate"] = win_rate(
        rows, "candidate_selected_acceleration_l2", "baseline_selected_acceleration_l2"
    )
    summary["candidate_beats_baseline_straightness_rate"] = win_rate(
        rows, "candidate_selected_straightness_error", "baseline_selected_straightness_error"
    )
    summary["candidate_beats_baseline_turning_point_rate"] = win_rate(
        rows, "candidate_selected_turning_point_error", "baseline_selected_turning_point_error"
    )
    summary["candidate_beats_baseline_oversmoothing_rate"] = win_rate(
        rows, "candidate_selected_oversmoothing_gap", "baseline_selected_oversmoothing_gap"
    )
    summary["candidate_beats_baseline_endpoint_rate"] = win_rate(
        rows,
        "candidate_selected_endpoint_translation_l2",
        "baseline_selected_endpoint_translation_l2",
    )
    summary["baseline_selected_goal_l2"] = summary["baseline_selected_endpoint_translation_l2"]
    summary["candidate_selected_goal_l2"] = summary["candidate_selected_endpoint_translation_l2"]
    summary["baseline_selected_immediate_loss_total"] = float(
        np.mean([float(row["baseline_immediate_loss_total"]) for row in rows])
    )
    summary["candidate_selected_immediate_loss_total"] = float(
        np.mean([float(row["candidate_immediate_loss_total"]) for row in rows])
    )
    for metric in tracked:
        summary[f"baseline_{metric}"] = summary[f"baseline_selected_{metric}"]
        summary[f"candidate_{metric}"] = summary[f"candidate_selected_{metric}"]
        summary[f"selected_{metric}"] = summary[f"candidate_selected_{metric}"]
        summary[f"raw_act_{metric}"] = summary[f"candidate_act_{metric}"]
    summary["baseline_speed_l2"] = summary["baseline_velocity_l2"]
    summary["candidate_speed_l2"] = summary["candidate_velocity_l2"]
    summary["selected_speed_l2"] = summary["candidate_velocity_l2"]
    summary["raw_act_speed_l2"] = summary["candidate_act_velocity_l2"]
    summary["baseline_goal_l2"] = summary["baseline_selected_goal_l2"]
    summary["candidate_goal_l2"] = summary["candidate_selected_goal_l2"]
    summary["selected_goal_l2"] = summary["candidate_selected_goal_l2"]
    summary["raw_act_goal_l2"] = float(
        np.mean([float(row["candidate_act_goal_l2"]) for row in rows])
    )
    summary["baseline_immediate_loss_total"] = summary["baseline_selected_immediate_loss_total"]
    summary["candidate_immediate_loss_total"] = summary["candidate_selected_immediate_loss_total"]
    summary["selected_immediate_loss_total"] = summary["candidate_selected_immediate_loss_total"]
    summary["raw_act_immediate_loss_total"] = float(
        np.mean([float(row["candidate_act_immediate_loss_total"]) for row in rows])
    )

    ranked_examples = rank_examples(rows, limit=int(config.max_examples))
    shape_wins = np.asarray(
        [
            int(row["candidate_selected_velocity_l2"] < row["baseline_selected_velocity_l2"])
            + int(
                row["candidate_selected_acceleration_l2"] < row["baseline_selected_acceleration_l2"]
            )
            + int(
                row["candidate_selected_straightness_error"]
                < row["baseline_selected_straightness_error"]
            )
            + int(
                row["candidate_selected_turning_point_error"]
                < row["baseline_selected_turning_point_error"]
            )
            for row in rows
        ],
        dtype=np.int32,
    )
    summary["candidate_nonlinear_acceptance_rate"] = float(
        np.mean(
            [
                int(
                    row["candidate_selected_translation_l2"]
                    < row["baseline_selected_translation_l2"]
                )
                and int(
                    row["candidate_selected_rotation_deg_mean"]
                    < row["baseline_selected_rotation_deg_mean"]
                )
                and int(shape_wins[idx] >= 2)
                for idx, row in enumerate(rows)
            ]
        )
    )
    summary["candidate_checkpoint_selection_tuple"] = list(
        chunk_metrics_for_checkpoint_selection(
            {
                "translation_l2": summary["candidate_selected_translation_l2"],
                "rotation_deg_mean": summary["candidate_selected_rotation_deg_mean"],
                "velocity_l2": summary["candidate_selected_velocity_l2"],
                "acceleration_l2": summary["candidate_selected_acceleration_l2"],
                "straightness_error": summary["candidate_selected_straightness_error"],
                "path_length_error": summary["candidate_selected_path_length_error"],
                "turning_point_error": summary["candidate_selected_turning_point_error"],
                "loss_total": summary["candidate_selected_immediate_loss_total"],
            }
        )
    )

    output_dir = comparison_output_dir(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "per_window.csv", rows)
    (output_dir / "metrics.json").write_text(
        json.dumps(json_ready(summary), indent=2), encoding="utf-8"
    )
    (output_dir / "ranked_examples.json").write_text(
        json.dumps(json_ready(ranked_examples), indent=2), encoding="utf-8"
    )
    payloads = example_payloads(
        ranked_examples=ranked_examples,
        rows_by_window={str(row["window_id"]): row for row in rows},
        baseline=baseline,
        candidate=candidate,
        windows_by_id=windows_by_id,
        indexed_cfg=indexed_cfg,
    )
    with (output_dir / "per_window_examples.jsonl").open("w", encoding="utf-8") as handle:
        for payload in payloads:
            handle.write(json.dumps(json_ready(payload)) + "\n")

    manifest = {
        "schema_version": "wm_candidate_selection.policy_chunk_eval_manifest.v1",
        "split": str(config.split),
        "baseline_run_dir": str(baseline.run_dir),
        "candidate_run_dir": str(candidate.run_dir),
        "baseline_controller_family": str(baseline.manifest.get("controller_family", "")),
        "candidate_controller_family": str(candidate.manifest.get("controller_family", "")),
        "baseline_metrics_path": str(baseline.run_dir / "metrics.json"),
        "candidate_metrics_path": str(candidate.run_dir / "metrics.json"),
        "baseline_decisions_path": str(baseline.run_dir / "decisions.jsonl"),
        "candidate_decisions_path": str(candidate.run_dir / "decisions.jsonl"),
        "windows_pkl": str(windows_pkl),
        "window_ids_file": (
            None if config.window_ids_file is None else str(config.window_ids_file)
        ),
        "require_window_ids_file": bool(config.require_window_ids_file),
        "action_keys": list(action_keys),
        "obs_len": int(obs_len),
        "pred_len": int(pred_len),
        "limit_windows": (None if config.limit_windows is None else int(config.limit_windows)),
        "single_window_index": (
            None if config.single_window_index is None else int(config.single_window_index)
        ),
        "baseline_label": str(config.baseline_label),
        "candidate_label": str(config.candidate_label),
        "baseline_runtime_seconds": metric_or_default(baseline.metrics, "runtime_seconds"),
        "candidate_runtime_seconds": metric_or_default(candidate.metrics, "runtime_seconds"),
        "baseline_candidate_count_mean": metric_or_default(
            baseline.metrics, "candidate_count_mean"
        ),
        "candidate_candidate_count_mean": metric_or_default(
            candidate.metrics, "candidate_count_mean"
        ),
        "baseline_candidate_count_max": metric_or_default(baseline.metrics, "candidate_count_max"),
        "candidate_candidate_count_max": metric_or_default(
            candidate.metrics, "candidate_count_max"
        ),
        "ranked_examples_path": str(output_dir / "ranked_examples.json"),
        "example_payloads_path": str(output_dir / "per_window_examples.jsonl"),
        "per_window_csv": str(output_dir / "per_window.csv"),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(json_ready(manifest), indent=2), encoding="utf-8"
    )

    summary_md = [
        "# Policy Chunk Comparison",
        "",
        f"- baseline_run_dir: `{baseline.run_dir}`",
        f"- candidate_run_dir: `{candidate.run_dir}`",
        f"- baseline_controller_family: `{summary['baseline_controller_family']}`",
        f"- candidate_controller_family: `{summary['candidate_controller_family']}`",
        f"- num_windows: `{summary['num_windows']}`",
        f"- baseline_runtime_seconds: `{summary['baseline_runtime_seconds']:.4f}`",
        f"- candidate_runtime_seconds: `{summary['candidate_runtime_seconds']:.4f}`",
        f"- baseline_candidate_count_mean: `{summary['baseline_candidate_count_mean']:.4f}`",
        f"- candidate_candidate_count_mean: `{summary['candidate_candidate_count_mean']:.4f}`",
        f"- candidate_beats_baseline_translation_rate: `{summary['candidate_beats_baseline_translation_rate']:.4f}`",  # noqa: E501
        f"- candidate_beats_baseline_rotation_rate: `{summary['candidate_beats_baseline_rotation_rate']:.4f}`",  # noqa: E501
        f"- candidate_beats_baseline_velocity_rate: `{summary['candidate_beats_baseline_velocity_rate']:.4f}`",  # noqa: E501
        f"- candidate_beats_baseline_acceleration_rate: `{summary['candidate_beats_baseline_acceleration_rate']:.4f}`",  # noqa: E501
        f"- candidate_beats_baseline_straightness_rate: `{summary['candidate_beats_baseline_straightness_rate']:.4f}`",  # noqa: E501
        f"- candidate_beats_baseline_turning_point_rate: `{summary['candidate_beats_baseline_turning_point_rate']:.4f}`",  # noqa: E501
        f"- candidate_nonlinear_acceptance_rate: `{summary['candidate_nonlinear_acceptance_rate']:.4f}`",  # noqa: E501
        "",
        "## Means",
        "",
        f"- baseline_selected_translation_l2: `{summary['baseline_selected_translation_l2']:.4f}`",
        f"- candidate_selected_translation_l2: `{summary['candidate_selected_translation_l2']:.4f}`",  # noqa: E501
        f"- baseline_selected_rotation_deg_mean: `{summary['baseline_selected_rotation_deg_mean']:.4f}`",  # noqa: E501
        f"- candidate_selected_rotation_deg_mean: `{summary['candidate_selected_rotation_deg_mean']:.4f}`",  # noqa: E501
        f"- baseline_selected_velocity_l2: `{summary['baseline_selected_velocity_l2']:.4f}`",
        f"- candidate_selected_velocity_l2: `{summary['candidate_selected_velocity_l2']:.4f}`",
        f"- baseline_selected_acceleration_l2: `{summary['baseline_selected_acceleration_l2']:.4f}`",  # noqa: E501
        f"- candidate_selected_acceleration_l2: `{summary['candidate_selected_acceleration_l2']:.4f}`",  # noqa: E501
        f"- baseline_selected_straightness_error: `{summary['baseline_selected_straightness_error']:.4f}`",  # noqa: E501
        f"- candidate_selected_straightness_error: `{summary['candidate_selected_straightness_error']:.4f}`",  # noqa: E501
        f"- baseline_selected_turning_point_error: `{summary['baseline_selected_turning_point_error']:.4f}`",  # noqa: E501
        f"- candidate_selected_turning_point_error: `{summary['candidate_selected_turning_point_error']:.4f}`",  # noqa: E501
        "",
        "## Interpretation",
        "",
        "This comparison answers whether the candidate controller is closer to the target chunk than the frozen baseline on the same windows.",  # noqa: E501
        "The nonlinear-acceptance rate is strict: candidate beats baseline on translation, rotation, and at least two shape metrics.",  # noqa: E501
        "",
        f"- ranked_examples_json: `{output_dir / 'ranked_examples.json'}`",
        f"- per_window_csv: `{output_dir / 'per_window.csv'}`",
    ]
    (output_dir / "summary.md").write_text("\n".join(summary_md) + "\n", encoding="utf-8")
    return output_dir
