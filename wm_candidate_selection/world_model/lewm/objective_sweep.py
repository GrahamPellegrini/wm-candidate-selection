from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Sequence

from wm_candidate_selection.evaluation.run_io import load_json_file
from wm_candidate_selection.policy.guard.comparison import (
    PolicyChunkEvalConfig,
    run_policy_chunk_eval,
)
from wm_candidate_selection.utils.paths import BenchmarkPaths
from wm_candidate_selection.world_model.lewm.guard import LewmGuardConfig, run_policy_guard_lewm


@dataclass(frozen=True)
class LewmObjectiveSweepConfig:
    split: str = "train_part1"
    baseline_run_dir: str | None = None
    export_dir: str | None = None
    pilot_dir: str | None = None
    windows_pkl: str | None = None
    window_ids_file: str | None = None
    require_window_ids_file: bool = False
    output_root: str | None = None
    limit_windows: int | None = 48
    single_window_index: int | None = None
    max_examples: int = 12
    baseline_label: str = "policy_guard"
    candidate_label: str = "policy_guard_lewm"
    modes: tuple[str, ...] = ("hybrid",)
    override_margins: tuple[float, ...] = (0.25, 0.5, 1.0)
    deviation_penalty_weights: tuple[float, ...] = (0.0, 1.0)
    support_penalty_weights: tuple[float, ...] = (0.0, 1.0, 4.0)
    planner_parameterizations: tuple[str, ...] = ("support_mix",)
    planner_num_samples: int = 64
    planner_iterations: int = 3
    planner_elite_fraction: float = 0.25
    planner_return_topk: int = 4
    planner_noise_scale: float = 0.05
    planner_min_std_scale: float = 0.02
    planner_std_decay: float = 0.7
    planner_basis_rank: int = 4
    planner_seed: int = 42
    selection_mode: str = "lewm_objective_sweep"
    reference_compare_run_dir: str | None = None


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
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


def _materialize_effective_window_ids_file(
    *,
    source_path: str | None,
    limit_windows: int | None,
    run_dir: Path,
) -> str | None:
    if source_path is None:
        return None
    source = Path(source_path)
    requested = [
        line.strip() for line in source.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if limit_windows is not None:
        requested = requested[: int(limit_windows)]
    out = run_dir / "effective_window_ids.txt"
    out.write_text("\n".join(requested) + ("\n" if requested else ""), encoding="utf-8")
    return str(out)


def _resolve_latest_lewm_branch(split: str) -> Path:
    root = BenchmarkPaths.from_env().runs_root / "egodex" / "policy_guard_lewm" / str(split)
    candidates = [path for path in root.glob("*/*") if path.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No LeWM guard runs found under: {root}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _resolve_latest_lewm_export(split: str) -> Path:
    root = BenchmarkPaths.from_env().runs_root / "egodex" / "lewm_export" / str(split)
    candidates = [path for path in root.glob("*/*") if path.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No LeWM export runs found under: {root}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _resolve_latest_lewm_pilot(split: str) -> Path:
    root = BenchmarkPaths.from_env().runs_root / "egodex" / "lewm_train" / str(split)
    candidates = [path for path in root.glob("*/*") if path.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No LeWM pilot runs found under: {root}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _default_reference_compare_run() -> Path:
    return (
        BenchmarkPaths.from_env().runs_root
        / "egodex"
        / "policy_chunk_compare"
        / "train_part1"
        / "chunk_compare"
        / "20260325-115032-831527"
    )


def _reference_metrics(reference_compare_run_dir: Path) -> dict[str, float]:
    metrics_path = reference_compare_run_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing reference compare metrics: {metrics_path}")
    payload = load_json_file(metrics_path)
    return {
        "candidate_nonlinear_acceptance_rate": float(
            payload.get("candidate_nonlinear_acceptance_rate", 0.0)
        ),
        "candidate_beats_baseline_translation_rate": float(
            payload.get("candidate_beats_baseline_translation_rate", 0.0)
        ),
        "candidate_beats_baseline_rotation_rate": float(
            payload.get("candidate_beats_baseline_rotation_rate", 0.0)
        ),
        "candidate_beats_baseline_velocity_rate": float(
            payload.get("candidate_beats_baseline_velocity_rate", 0.0)
        ),
        "candidate_beats_baseline_acceleration_rate": float(
            payload.get("candidate_beats_baseline_acceleration_rate", 0.0)
        ),
        "candidate_beats_baseline_straightness_rate": float(
            payload.get("candidate_beats_baseline_straightness_rate", 0.0)
        ),
        "candidate_beats_baseline_turning_point_rate": float(
            payload.get("candidate_beats_baseline_turning_point_rate", 0.0)
        ),
        "candidate_beats_baseline_oversmoothing_rate": float(
            payload.get("candidate_beats_baseline_oversmoothing_rate", 0.0)
        ),
    }


def run_lewm_objective_sweep(config: LewmObjectiveSweepConfig) -> Path:
    paths = BenchmarkPaths.from_env()
    output_root = Path(config.output_root or (paths.runs_root / "egodex" / "lewm_objective_sweep"))
    run_dir = (
        output_root / str(config.split) / "lewm_objective_sweep" / time.strftime("%Y%m%d-%H%M%S")
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    baseline_run_dir = (
        Path(config.baseline_run_dir)
        if config.baseline_run_dir is not None
        else _resolve_latest_lewm_branch(config.split)
    )
    export_dir = (
        Path(config.export_dir)
        if config.export_dir is not None
        else _resolve_latest_lewm_export(config.split)
    )
    pilot_dir = (
        Path(config.pilot_dir)
        if config.pilot_dir is not None
        else _resolve_latest_lewm_pilot(config.split)
    )
    reference_compare_run_dir = (
        Path(config.reference_compare_run_dir)
        if config.reference_compare_run_dir is not None
        else _default_reference_compare_run()
    )
    reference_metrics = _reference_metrics(reference_compare_run_dir)
    effective_window_ids_file = _materialize_effective_window_ids_file(
        source_path=config.window_ids_file,
        limit_windows=config.limit_windows,
        run_dir=run_dir,
    )

    rows: list[dict[str, Any]] = []
    best_row: dict[str, Any] | None = None
    combo_index = 0
    for (
        planner_parameterization,
        mode,
        override_margin,
        deviation_penalty_weight,
        support_penalty_weight,
    ) in product(
        config.planner_parameterizations,
        config.modes,
        config.override_margins,
        config.deviation_penalty_weights,
        config.support_penalty_weights,
    ):
        combo_index += 1
        lewm_run = run_policy_guard_lewm(
            LewmGuardConfig(
                split=str(config.split),
                baseline_run_dir=str(baseline_run_dir),
                export_dir=str(export_dir),
                pilot_dir=str(pilot_dir),
                windows_pkl=(str(config.windows_pkl) if config.windows_pkl is not None else None),
                window_ids_file=effective_window_ids_file,
                require_window_ids_file=bool(config.require_window_ids_file),
                output_root=str(run_dir / "lewm_runs"),
                limit_windows=config.limit_windows,
                single_window_index=config.single_window_index,
                max_examples=int(config.max_examples),
                baseline_label=str(config.baseline_label),
                candidate_label=str(config.candidate_label),
                mode=str(mode),
                override_margin=float(override_margin),
                planner_parameterization=str(planner_parameterization),
                planner_num_samples=int(config.planner_num_samples),
                planner_iterations=int(config.planner_iterations),
                planner_elite_fraction=float(config.planner_elite_fraction),
                planner_return_topk=int(config.planner_return_topk),
                planner_noise_scale=float(config.planner_noise_scale),
                planner_min_std_scale=float(config.planner_min_std_scale),
                planner_std_decay=float(config.planner_std_decay),
                planner_basis_rank=int(config.planner_basis_rank),
                planner_seed=int(config.planner_seed),
                deviation_penalty_weight=float(deviation_penalty_weight),
                support_penalty_weight=float(support_penalty_weight),
            )
        )
        lewm_metrics = load_json_file(lewm_run / "metrics.json")
        emitted_candidate_run_dir = lewm_metrics.get("emitted_candidate_run_dir")
        compare_run: Path | None = None
        compare_metrics: dict[str, Any] = {}
        if emitted_candidate_run_dir:
            compare_run = run_policy_chunk_eval(
                PolicyChunkEvalConfig(
                    baseline_run_dir=str(baseline_run_dir),
                    candidate_run_dir=str(emitted_candidate_run_dir),
                    split=str(config.split),
                    windows_pkl=(
                        str(config.windows_pkl) if config.windows_pkl is not None else None
                    ),
                    window_ids_file=effective_window_ids_file,
                    require_window_ids_file=bool(config.require_window_ids_file),
                    output_root=str(run_dir / "chunk_compare"),
                    limit_windows=config.limit_windows,
                    single_window_index=config.single_window_index,
                    max_examples=int(config.max_examples),
                    baseline_label=str(config.baseline_label),
                    candidate_label=str(config.candidate_label),
                )
            )
            compare_metrics = load_json_file(compare_run / "metrics.json")
        row = {
            "combo_index": int(combo_index),
            "planner_parameterization": str(planner_parameterization),
            "mode": str(mode),
            "override_margin": float(override_margin),
            "deviation_penalty_weight": float(deviation_penalty_weight),
            "support_penalty_weight": float(support_penalty_weight),
            "baseline_run_dir": str(baseline_run_dir),
            "lewm_run_dir": str(lewm_run),
            "emitted_candidate_run_dir": (
                None if not emitted_candidate_run_dir else str(emitted_candidate_run_dir)
            ),
            "compare_run_dir": (None if compare_run is None else str(compare_run)),
            "has_emitted_candidate_run": bool(emitted_candidate_run_dir),
            "lewm_choice_non_act_rate": float(lewm_metrics.get("lewm_choice_non_act_rate", 0.0)),
            "lewm_choice_matches_baseline_rate": float(
                lewm_metrics.get("lewm_choice_matches_baseline_rate", 0.0)
            ),
            "lewm_choice_beats_act_rate": float(
                lewm_metrics.get("lewm_choice_beats_act_rate", 0.0)
            ),
            "lewm_chunk_beats_act_translation_rate": float(
                lewm_metrics.get("lewm_chunk_beats_act_translation_rate", 0.0)
            ),
            "lewm_chunk_beats_baseline_translation_rate": float(
                lewm_metrics.get("lewm_chunk_beats_baseline_translation_rate", 0.0)
            ),
            "lewm_chunk_beats_baseline_both_rate": float(
                lewm_metrics.get("lewm_chunk_beats_baseline_both_rate", 0.0)
            ),
            "candidate_nonlinear_acceptance_rate": float(
                compare_metrics.get("candidate_nonlinear_acceptance_rate", 0.0)
            ),
            "candidate_beats_baseline_translation_rate": float(
                compare_metrics.get("candidate_beats_baseline_translation_rate", 0.0)
            ),
            "candidate_beats_baseline_rotation_rate": float(
                compare_metrics.get("candidate_beats_baseline_rotation_rate", 0.0)
            ),
            "candidate_beats_baseline_velocity_rate": float(
                compare_metrics.get("candidate_beats_baseline_velocity_rate", 0.0)
            ),
            "candidate_beats_baseline_acceleration_rate": float(
                compare_metrics.get("candidate_beats_baseline_acceleration_rate", 0.0)
            ),
            "candidate_beats_baseline_straightness_rate": float(
                compare_metrics.get("candidate_beats_baseline_straightness_rate", 0.0)
            ),
            "candidate_beats_baseline_turning_point_rate": float(
                compare_metrics.get("candidate_beats_baseline_turning_point_rate", 0.0)
            ),
            "candidate_beats_baseline_oversmoothing_rate": float(
                compare_metrics.get("candidate_beats_baseline_oversmoothing_rate", 0.0)
            ),
            "candidate_selected_immediate_loss_total": float(
                compare_metrics.get("candidate_selected_immediate_loss_total", 0.0)
            ),
            "candidate_goal_l2": float(compare_metrics.get("candidate_goal_l2", 0.0)),
        }
        row["passes_reference_translation"] = bool(
            row["candidate_beats_baseline_translation_rate"]
            >= reference_metrics["candidate_beats_baseline_translation_rate"]
        )
        row["passes_reference_nonlinear"] = bool(
            row["candidate_nonlinear_acceptance_rate"]
            >= reference_metrics["candidate_nonlinear_acceptance_rate"]
        )
        row["passes_reference_rotation"] = bool(
            row["candidate_beats_baseline_rotation_rate"]
            >= reference_metrics["candidate_beats_baseline_rotation_rate"]
        )
        row["passes_all_filters"] = bool(
            row["passes_reference_translation"] and row["passes_reference_rotation"]
        )
        rows.append(row)

        if row["passes_all_filters"]:
            if best_row is None:
                best_row = row
            else:
                current_key = (
                    float(row["candidate_nonlinear_acceptance_rate"]),
                    float(row["candidate_beats_baseline_translation_rate"]),
                    float(row["candidate_beats_baseline_rotation_rate"]),
                    float(row["lewm_choice_non_act_rate"]),
                    -float(row["candidate_selected_immediate_loss_total"]),
                )
                best_key = (
                    float(best_row["candidate_nonlinear_acceptance_rate"]),
                    float(best_row["candidate_beats_baseline_translation_rate"]),
                    float(best_row["candidate_beats_baseline_rotation_rate"]),
                    float(best_row["lewm_choice_non_act_rate"]),
                    -float(best_row["candidate_selected_immediate_loss_total"]),
                )
                if current_key > best_key:
                    best_row = row

    if best_row is None:
        best_row = max(
            rows,
            key=lambda row: (
                float(row["candidate_nonlinear_acceptance_rate"]),
                float(row["candidate_beats_baseline_translation_rate"]),
                float(row["candidate_beats_baseline_rotation_rate"]),
                float(row["lewm_choice_non_act_rate"]),
                -float(row["candidate_selected_immediate_loss_total"]),
            ),
        )

    _write_csv(run_dir / "objective_sweep_results.csv", rows)
    _write_csv(
        paths.runs_root / "egodex" / "lewm_objective_sweep" / "objective_comparison.csv", rows
    )

    best_config = {
        "selection_mode": str(config.selection_mode),
        "baseline_run_dir": str(baseline_run_dir),
        "export_dir": str(export_dir),
        "pilot_dir": str(pilot_dir),
        "reference_compare_run_dir": str(reference_compare_run_dir),
        "window_ids_file": effective_window_ids_file,
        "require_window_ids_file": bool(config.require_window_ids_file),
        "mode": str(best_row["mode"]),
        "override_margin": float(best_row["override_margin"]),
        "deviation_penalty_weight": float(best_row["deviation_penalty_weight"]),
        "support_penalty_weight": float(best_row["support_penalty_weight"]),
        "planner_parameterization": str(best_row["planner_parameterization"]),
        "planner_num_samples": int(config.planner_num_samples),
        "planner_iterations": int(config.planner_iterations),
        "planner_elite_fraction": float(config.planner_elite_fraction),
        "planner_return_topk": int(config.planner_return_topk),
        "planner_noise_scale": float(config.planner_noise_scale),
        "planner_min_std_scale": float(config.planner_min_std_scale),
        "planner_std_decay": float(config.planner_std_decay),
        "planner_basis_rank": int(config.planner_basis_rank),
        "planner_seed": int(config.planner_seed),
        "reference_metrics": reference_metrics,
        "selected_run_dir": str(best_row["lewm_run_dir"]),
        "selected_candidate_run_dir": best_row["emitted_candidate_run_dir"],
        "selected_compare_run_dir": best_row["compare_run_dir"],
        "strict_filters_satisfied": bool(best_row["passes_all_filters"]),
    }
    (run_dir / "best_config.json").write_text(json.dumps(best_config, indent=2), encoding="utf-8")
    (run_dir / "comparison.md").write_text(
        "\n".join(
            [
                "# LeWM Objective Sweep",
                "",
                f"- baseline_run_dir: `{baseline_run_dir}`",
                f"- export_dir: `{export_dir}`",
                f"- pilot_dir: `{pilot_dir}`",
                f"- reference_compare_run_dir: `{reference_compare_run_dir}`",
                f"- window_ids_file: `{effective_window_ids_file}`",
                f"- selected_run_dir: `{best_row['lewm_run_dir']}`",
                f"- selected_candidate_run_dir: `{best_row['emitted_candidate_run_dir']}`",
                f"- selected_compare_run_dir: `{best_row['compare_run_dir']}`",
                f"- has_emitted_candidate_run: `{bool(best_row['has_emitted_candidate_run'])}`",
                f"- planner_parameterization: `{best_row['planner_parameterization']}`",
                f"- mode: `{best_row['mode']}`",
                f"- override_margin: `{float(best_row['override_margin']):.4f}`",
                f"- deviation_penalty_weight: `{float(best_row['deviation_penalty_weight']):.4f}`",
                f"- support_penalty_weight: `{float(best_row['support_penalty_weight']):.4f}`",
                "- candidate_nonlinear_acceptance_rate: `"
                f"{float(best_row['candidate_nonlinear_acceptance_rate']):.4f}`",
                "- candidate_beats_baseline_translation_rate: `"
                f"{float(best_row['candidate_beats_baseline_translation_rate']):.4f}`",
                "- candidate_beats_baseline_rotation_rate: `"
                f"{float(best_row['candidate_beats_baseline_rotation_rate']):.4f}`",
                f"- lewm_choice_non_act_rate: `{float(best_row['lewm_choice_non_act_rate']):.4f}`",
                f"- strict_filters_satisfied: `{bool(best_row['passes_all_filters'])}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "wm_candidate_selection.lewm_objective_sweep_manifest.v1",
                "stage_name": "lewm_objective_sweep",
                "split": str(config.split),
                "baseline_run_dir": str(baseline_run_dir),
                "export_dir": str(export_dir),
                "pilot_dir": str(pilot_dir),
                "reference_compare_run_dir": str(reference_compare_run_dir),
                "window_ids_file": effective_window_ids_file,
                "require_window_ids_file": bool(config.require_window_ids_file),
                "objective_sweep_results_csv": str(run_dir / "objective_sweep_results.csv"),
                "best_config_json": str(run_dir / "best_config.json"),
                "comparison_markdown": str(run_dir / "comparison.md"),
                "canonical_comparison_csv": str(
                    paths.runs_root / "egodex" / "lewm_objective_sweep" / "objective_comparison.csv"
                ),
                "strict_filters_satisfied": bool(best_row["passes_all_filters"]),
                "selected_run_dir": str(best_row["lewm_run_dir"]),
                "selected_candidate_run_dir": str(best_row["emitted_candidate_run_dir"]),
                "selected_compare_run_dir": str(best_row["compare_run_dir"]),
                "has_emitted_candidate_run": bool(best_row["has_emitted_candidate_run"]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return run_dir
