from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Sequence

from wm_candidate_selection.utils.paths import BenchmarkPaths
from wm_candidate_selection.world_model.vjepa2_ac.artifact_guard import (
    run_policy_guard_from_artifacts as run_policy_guard,
)
from wm_candidate_selection.world_model.vjepa2_ac.guard_config import PolicyGuardConfig


@dataclass(frozen=True)
class PolicyGuardSweepConfig:
    split: str = "train_part1"
    baseline_run_dir: str | None = None
    output_root: str | None = None
    checkpoint_path: str | None = None
    adapter_json: str | None = None
    world_model_dir: str | None = None
    windows_pkl: str | None = None
    batch_size: int | None = None
    num_workers: int = 4
    device: str = "auto"
    eval_ratio: float | None = None
    sampler_seed: int | None = None
    seed: int | None = None
    max_eval_batches: int | None = 32
    limit_windows: int | None = None
    single_window_index: int | None = None
    window_ids_file: str | None = None
    bank_windows_per_task: int = 256
    goal_weight: float = 1.0
    action_repr: str = "policy_state_delta"
    candidate_source: str = "retrieval"
    planner_parameterization: str = "basis_groups"
    planner_num_samples: int = 64
    planner_iterations: int = 3
    planner_elite_fraction: float = 0.25
    planner_return_topk: int = 4
    planner_noise_scale: float = 0.05
    planner_min_std_scale: float = 0.02
    planner_std_decay: float = 0.7
    planner_basis_rank: int = 4
    planner_seed: int | None = None
    uncertainty_weight: float = 0.25
    uncertainty_threshold: float | None = 0.14
    selection_mode: str = "act_first_constrained"
    override_margins: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5)
    support_weights: tuple[float, ...] = (0.1, 0.15)
    action_ood_weights: tuple[float, ...] = (0.1,)
    policy_deviation_weights: tuple[float, ...] = (0.05,)
    retrieval_topks: tuple[int, ...] = (4,)
    retrieval_metrics: tuple[str, ...] = ("hybrid",)
    min_progress_gains_over_act: tuple[float, ...] = (0.0, 0.25, 0.5)
    max_support_increases_over_act: tuple[float, ...] = (0.25, 0.5)
    max_action_ood_increases_over_act: tuple[float, ...] = (0.0, 0.25)
    max_uncertainty_increase_over_act: float = 0.0


def _resolve_latest_guard_run(split: str) -> Path:
    root = (
        BenchmarkPaths.from_env().runs_root
        / "egodex"
        / "policy_guard"
        / str(split)
        / "candidate_lookahead"
    )
    candidates = [path for path in root.iterdir() if path.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No policy_guard runs found under: {root}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _load_metrics(run_dir: Path) -> dict[str, Any]:
    return json.loads((Path(run_dir) / "metrics.json").read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def run_policy_guard_sweep(config: PolicyGuardSweepConfig) -> Path:
    paths = BenchmarkPaths.from_env()
    output_root = Path(config.output_root or (paths.runs_root / "egodex" / "policy_guard_sweep"))
    run_dir = (
        output_root
        / str(config.split)
        / "candidate_lookahead_sweep"
        / time.strftime("%Y%m%d-%H%M%S")
    )
    candidates_root = run_dir / "candidates"
    run_dir.mkdir(parents=True, exist_ok=True)

    reference_baseline_dir = (
        Path(config.baseline_run_dir)
        if config.baseline_run_dir is not None
        else _resolve_latest_guard_run(config.split)
    )

    calibration_run = run_policy_guard(
        PolicyGuardConfig(
            checkpoint_path=config.checkpoint_path,
            adapter_json=config.adapter_json,
            world_model_dir=config.world_model_dir,
            split=str(config.split),
            windows_pkl=config.windows_pkl,
            output_root=str(candidates_root),
            batch_size=config.batch_size,
            num_workers=int(config.num_workers),
            device=str(config.device),
            eval_ratio=config.eval_ratio,
            sampler_seed=config.sampler_seed,
            seed=config.seed,
            max_eval_batches=config.max_eval_batches,
            limit_windows=config.limit_windows,
            single_window_index=config.single_window_index,
            window_ids_file=config.window_ids_file,
            retrieval_topk=4,
            bank_windows_per_task=int(config.bank_windows_per_task),
            goal_weight=float(config.goal_weight),
            action_repr=str(config.action_repr),
            candidate_source=str(config.candidate_source),
            planner_parameterization=str(config.planner_parameterization),
            planner_num_samples=int(config.planner_num_samples),
            planner_iterations=int(config.planner_iterations),
            planner_elite_fraction=float(config.planner_elite_fraction),
            planner_return_topk=int(config.planner_return_topk),
            planner_noise_scale=float(config.planner_noise_scale),
            planner_min_std_scale=float(config.planner_min_std_scale),
            planner_std_decay=float(config.planner_std_decay),
            planner_basis_rank=int(config.planner_basis_rank),
            planner_seed=config.planner_seed,
            support_weight=0.25,
            action_ood_weight=0.1,
            policy_deviation_weight=0.05,
            selection_mode="best_score",
            retrieval_metric="latent",
            uncertainty_weight=float(config.uncertainty_weight),
            uncertainty_threshold=config.uncertainty_threshold,
        )
    )
    calibration_metrics = _load_metrics(calibration_run)
    baseline_goal_improvement = float(calibration_metrics["act_goal_l2"]) - float(
        calibration_metrics["selected_goal_l2"]
    )
    baseline_selected_loss = float(calibration_metrics["selected_immediate_loss_total"])
    calibration = json.loads((calibration_run / "calibration.json").read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    best_row: dict[str, Any] | None = None
    for (
        override_margin,
        support_weight,
        action_ood_weight,
        policy_dev_weight,
        retrieval_topk,
        retrieval_metric,
        min_progress_gain_over_act,
        max_support_increase_over_act,
        max_action_ood_increase_over_act,
    ) in product(
        config.override_margins,
        config.support_weights,
        config.action_ood_weights,
        config.policy_deviation_weights,
        config.retrieval_topks,
        config.retrieval_metrics,
        config.min_progress_gains_over_act,
        config.max_support_increases_over_act,
        config.max_action_ood_increases_over_act,
    ):
        out_dir = run_policy_guard(
            PolicyGuardConfig(
                checkpoint_path=config.checkpoint_path,
                adapter_json=config.adapter_json,
                world_model_dir=config.world_model_dir,
                split=str(config.split),
                windows_pkl=config.windows_pkl,
                output_root=str(candidates_root),
                batch_size=config.batch_size,
                num_workers=int(config.num_workers),
                device=str(config.device),
                eval_ratio=config.eval_ratio,
                sampler_seed=config.sampler_seed,
                seed=config.seed,
                max_eval_batches=config.max_eval_batches,
                limit_windows=config.limit_windows,
                single_window_index=config.single_window_index,
                window_ids_file=config.window_ids_file,
                retrieval_topk=int(retrieval_topk),
                bank_windows_per_task=int(config.bank_windows_per_task),
                goal_weight=float(config.goal_weight),
                action_repr=str(config.action_repr),
                candidate_source=str(config.candidate_source),
                planner_parameterization=str(config.planner_parameterization),
                planner_num_samples=int(config.planner_num_samples),
                planner_iterations=int(config.planner_iterations),
                planner_elite_fraction=float(config.planner_elite_fraction),
                planner_return_topk=int(config.planner_return_topk),
                planner_noise_scale=float(config.planner_noise_scale),
                planner_min_std_scale=float(config.planner_min_std_scale),
                planner_std_decay=float(config.planner_std_decay),
                planner_basis_rank=int(config.planner_basis_rank),
                planner_seed=config.planner_seed,
                support_weight=float(support_weight),
                action_ood_weight=float(action_ood_weight),
                policy_deviation_weight=float(policy_dev_weight),
                selection_mode=str(config.selection_mode),
                override_margin=float(override_margin),
                max_policy_deviation=0.35,
                min_progress_gain_over_act=float(min_progress_gain_over_act),
                max_support_increase_over_act=float(max_support_increase_over_act),
                max_action_ood_increase_over_act=float(max_action_ood_increase_over_act),
                max_uncertainty_increase_over_act=float(config.max_uncertainty_increase_over_act),
                retrieval_metric=str(retrieval_metric),
                uncertainty_weight=float(config.uncertainty_weight),
                uncertainty_threshold=config.uncertainty_threshold,
                term_calibration=calibration,
            )
        )
        metrics = _load_metrics(out_dir)
        goal_improvement = float(metrics["act_goal_l2"]) - float(metrics["selected_goal_l2"])
        row = {
            "run_dir": str(out_dir),
            "selection_mode": str(config.selection_mode),
            "override_margin": float(override_margin),
            "support_weight": float(support_weight),
            "action_ood_weight": float(action_ood_weight),
            "policy_deviation_weight": float(policy_dev_weight),
            "retrieval_topk": int(retrieval_topk),
            "retrieval_metric": str(retrieval_metric),
            "min_progress_gain_over_act": float(min_progress_gain_over_act),
            "max_support_increase_over_act": float(max_support_increase_over_act),
            "max_action_ood_increase_over_act": float(max_action_ood_increase_over_act),
            "max_uncertainty_increase_over_act": float(config.max_uncertainty_increase_over_act),
            "goal_improvement": float(goal_improvement),
            "selected_immediate_loss_total": float(metrics["selected_immediate_loss_total"]),
            "selected_goal_l2": float(metrics["selected_goal_l2"]),
            "act_selected_rate": float(metrics["act_selected_rate"]),
            "non_act_worse_immediate_rate": float(metrics.get("non_act_worse_immediate_rate", 0.0)),
            "goal_retention_ratio": float(goal_improvement / baseline_goal_improvement)
            if baseline_goal_improvement > 0.0
            else 0.0,
            "loss_ratio_vs_baseline": float(
                metrics["selected_immediate_loss_total"] / baseline_selected_loss
            )
            if baseline_selected_loss > 0.0
            else 1.0,
            "passes_goal_filter": bool(goal_improvement >= (0.75 * baseline_goal_improvement)),
            "passes_loss_filter": bool(
                float(metrics["selected_immediate_loss_total"]) <= (1.10 * baseline_selected_loss)
            ),
        }
        row["passes_all_filters"] = bool(row["passes_goal_filter"] and row["passes_loss_filter"])
        rows.append(row)

        if not row["passes_all_filters"]:
            continue
        if best_row is None:
            best_row = row
            continue
        if float(row["act_selected_rate"]) > float(best_row["act_selected_rate"]):
            best_row = row
            continue
        if float(row["act_selected_rate"]) == float(best_row["act_selected_rate"]):
            if float(row["non_act_worse_immediate_rate"]) < float(
                best_row["non_act_worse_immediate_rate"]
            ):
                best_row = row

    strict_filters_satisfied = best_row is not None
    if best_row is None:
        best_row = min(
            rows,
            key=lambda row: (
                max(0.0, 0.75 - float(row["goal_retention_ratio"])),
                max(0.0, float(row["loss_ratio_vs_baseline"]) - 1.10),
                -float(row["act_selected_rate"]),
                float(row["non_act_worse_immediate_rate"]),
            ),
        )

    best_config = {
        "selection_mode": str(config.selection_mode),
        "action_repr": str(config.action_repr),
        "candidate_source": str(config.candidate_source),
        "planner_parameterization": str(config.planner_parameterization),
        "planner_num_samples": int(config.planner_num_samples),
        "planner_iterations": int(config.planner_iterations),
        "planner_elite_fraction": float(config.planner_elite_fraction),
        "planner_return_topk": int(config.planner_return_topk),
        "planner_noise_scale": float(config.planner_noise_scale),
        "planner_min_std_scale": float(config.planner_min_std_scale),
        "planner_std_decay": float(config.planner_std_decay),
        "planner_basis_rank": int(config.planner_basis_rank),
        "planner_seed": config.planner_seed,
        "uncertainty_weight": float(config.uncertainty_weight),
        "uncertainty_threshold": config.uncertainty_threshold,
        "retrieval_metric": str(best_row["retrieval_metric"]),
        "retrieval_topk": int(best_row["retrieval_topk"]),
        "goal_weight": float(config.goal_weight),
        "support_weight": float(best_row["support_weight"]),
        "action_ood_weight": float(best_row["action_ood_weight"]),
        "policy_deviation_weight": float(best_row["policy_deviation_weight"]),
        "override_margin": float(best_row["override_margin"]),
        "max_policy_deviation": 0.35,
        "min_progress_gain_over_act": float(best_row["min_progress_gain_over_act"]),
        "max_support_increase_over_act": float(best_row["max_support_increase_over_act"]),
        "max_action_ood_increase_over_act": float(best_row["max_action_ood_increase_over_act"]),
        "max_uncertainty_increase_over_act": float(best_row["max_uncertainty_increase_over_act"]),
        "term_calibration": calibration,
        "reference_baseline_run_dir": str(reference_baseline_dir),
        "baseline_run_dir": str(calibration_run),
        "baseline_goal_improvement": float(baseline_goal_improvement),
        "baseline_selected_immediate_loss_total": float(baseline_selected_loss),
        "selected_run_dir": str(best_row["run_dir"]),
        "strict_filters_satisfied": bool(strict_filters_satisfied),
        "window_ids_file": config.window_ids_file,
    }

    _write_csv(run_dir / "sweep_results.csv", rows)
    _write_csv(paths.runs_root / "egodex" / "policy_guard" / "lookahead_comparison.csv", rows)
    (run_dir / "best_config.json").write_text(json.dumps(best_config, indent=2), encoding="utf-8")
    (run_dir / "comparison.md").write_text(
        "\n".join(
            [
                "# Policy Guard Sweep",
                "",
                f"- reference_baseline_run_dir: `{reference_baseline_dir}`",
                f"- subset_baseline_run_dir: `{calibration_run}`",
                f"- baseline_goal_improvement: `{baseline_goal_improvement:.4f}`",
                f"- baseline_selected_immediate_loss_total: `{baseline_selected_loss:.4f}`",
                f"- selection_mode: `{config.selection_mode}`",
                f"- best_run_dir: `{best_row['run_dir']}`",
                f"- strict_filters_satisfied: `{strict_filters_satisfied}`",
                f"- best_act_selected_rate: `{float(best_row['act_selected_rate']):.4f}`",
                "- best_non_act_worse_immediate_rate: "
                f"`{float(best_row['non_act_worse_immediate_rate']):.4f}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "wm_candidate_selection.policy_guard_sweep_manifest.v1",
                "split": str(config.split),
                "reference_baseline_run_dir": str(reference_baseline_dir),
                "baseline_run_dir": str(calibration_run),
                "baseline_goal_improvement": float(baseline_goal_improvement),
                "baseline_selected_immediate_loss_total": float(baseline_selected_loss),
                "strict_filters_satisfied": bool(strict_filters_satisfied),
                "sweep_results_csv": str(run_dir / "sweep_results.csv"),
                "best_config_json": str(run_dir / "best_config.json"),
                "comparison_markdown": str(run_dir / "comparison.md"),
                "canonical_comparison_csv": str(
                    paths.runs_root / "egodex" / "policy_guard" / "lookahead_comparison.csv"
                ),
                "calibration_run_dir": str(calibration_run),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return run_dir
