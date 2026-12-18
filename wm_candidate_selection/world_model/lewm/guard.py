from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from wm_candidate_selection.data.pipeline import load_windows
from wm_candidate_selection.evaluation.run_io import RunArtifacts as _GuardRunArtifacts
from wm_candidate_selection.policy.guard.planner import (
    PlannerSearchConfig,
    planner_search_config_from_values,
)
from wm_candidate_selection.policy.shared.common import load_ordered_ids, resolve_ordered_window_ids
from wm_candidate_selection.policy.shared.data import IndexedPolicyDataConfig
from wm_candidate_selection.utils.paths import BenchmarkPaths
from wm_candidate_selection.world_model.lewm.artifacts import (
    WorkspaceArtifacts as _WorkspaceArtifacts,
)
from wm_candidate_selection.world_model.lewm.artifacts import (
    load_guard_run as _load_guard_run,
)
from wm_candidate_selection.world_model.lewm.artifacts import (
    load_workspace as _load_workspace,
)
from wm_candidate_selection.world_model.lewm.artifacts import (
    resolve_latest_guard_run as _resolve_latest_guard_run,
)
from wm_candidate_selection.world_model.lewm.artifacts import (
    resolve_latest_lewm_export as _resolve_latest_lewm_export,
)
from wm_candidate_selection.world_model.lewm.artifacts import (
    resolve_latest_lewm_pilot as _resolve_latest_lewm_pilot,
)
from wm_candidate_selection.world_model.lewm.guard_checkpoint import load_checkpoint
from wm_candidate_selection.world_model.lewm.guard_loop import process_window
from wm_candidate_selection.world_model.lewm.guard_loop_config import (
    LewmGuardAccumulators,
    LewmGuardLoopContext,
)
from wm_candidate_selection.world_model.lewm.guard_output import finalize_guard_outputs
from wm_candidate_selection.world_model.lewm.runtime import (
    align_window_to_export,
    load_lewm_runtime,
)


@dataclass(frozen=True)
class LewmGuardConfig:
    split: str = "train_part1"
    baseline_run_dir: str | None = None
    candidate_run_dir: str | None = None
    checkpoint_path: str | None = None
    export_dir: str | None = None
    pilot_dir: str | None = None
    windows_pkl: str | None = None
    output_root: str | None = None
    window_ids_file: str | None = None
    require_window_ids_file: bool = False
    limit_windows: int | None = None
    single_window_index: int | None = None
    max_examples: int = 12
    baseline_label: str = "policy_guard"
    candidate_label: str = "policy_guard_lewm"
    mode: str = "replay"
    override_margin: float = 0.0
    planner_parameterization: str = "support_mix"
    planner_num_samples: int = 64
    planner_iterations: int = 3
    planner_elite_fraction: float = 0.25
    planner_return_topk: int = 4
    planner_noise_scale: float = 0.05
    planner_min_std_scale: float = 0.02
    planner_std_decay: float = 0.7
    planner_basis_rank: int = 4
    planner_seed: int = 42
    deviation_penalty_weight: float = 0.0
    support_penalty_weight: float = 0.0
    rollout_prefix_steps: int = 1
    rollout_discount: float = 0.75
    resume_dir: str | None = None
    progress_every: int = 500


def _resolve_windows_pkl(config: LewmGuardConfig, baseline: _GuardRunArtifacts) -> Path:
    if config.windows_pkl is not None:
        return Path(config.windows_pkl)
    windows_pkl = baseline.manifest.get("windows_pkl")
    if not windows_pkl:
        raise ValueError("Baseline guard manifest missing windows_pkl")
    return Path(str(windows_pkl))


def _resolve_obs_pred_lengths(
    config: LewmGuardConfig, baseline: _GuardRunArtifacts
) -> tuple[int, int]:
    checkpoint_path = config.checkpoint_path or baseline.manifest.get("checkpoint_path")
    if not checkpoint_path:
        raise ValueError("Baseline guard manifest missing checkpoint_path")
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    train_cfg = checkpoint.get("config") or {}
    obs_len = train_cfg.get("obs_len")
    pred_len = train_cfg.get("pred_len")
    if obs_len is None or pred_len is None:
        raise ValueError("Could not resolve obs_len/pred_len from baseline checkpoint")
    return int(obs_len), int(pred_len)


def _windows_by_id(windows_pkl: Path) -> dict[str, Any]:
    return {
        f"{row.task}/{row.episode_id}/{int(row.t0)}": row for row in load_windows(str(windows_pkl))
    }


def _selected_window_ids(
    baseline: _GuardRunArtifacts,
    candidate: _GuardRunArtifacts | None,
    config: LewmGuardConfig,
) -> list[str]:
    if bool(config.require_window_ids_file) and config.window_ids_file is None:
        raise ValueError("This benchmark requires an explicit --window-ids-file")
    return resolve_ordered_window_ids(
        requested_ids=(
            load_ordered_ids(config.window_ids_file) if config.window_ids_file is not None else None
        ),
        primary_ids=baseline.decisions_by_window.keys(),
        secondary_ids=(
            candidate.decisions_by_window.keys()
            if candidate is not None and candidate.decisions_by_window
            else None
        ),
        limit_windows=config.limit_windows,
        single_window_index=config.single_window_index,
        item_label="single_window",
        missing_context="requested LeWM windows",
    )


def _filter_window_ids_to_export_coverage(
    window_ids: Sequence[str],
    *,
    windows_by_id: Mapping[str, Any],
    runtime: Any,
    obs_len: int,
    pred_len: int,
    limit_windows: int | None,
) -> list[str]:
    aligned: list[str] = []
    for window_id in window_ids:
        window = windows_by_id.get(str(window_id))
        if window is None:
            continue
        row = align_window_to_export(
            runtime,
            task=str(window.task),
            episode_id=str(window.episode_id),
            t0=int(window.t0),
            obs_len=int(obs_len),
            pred_len=int(pred_len),
        )
        if row is None:
            continue
        aligned.append(str(window_id))
        if limit_windows is not None and len(aligned) >= int(limit_windows):
            break
    return aligned


def _alignment_checks(
    baseline: _GuardRunArtifacts, workspace: _WorkspaceArtifacts, *, expected_split: str
) -> dict[str, Any]:
    baseline_split = str(baseline.manifest.get("split") or expected_split)
    export_split = str(workspace.export_manifest.get("split_name", ""))
    baseline_action_keys = tuple(str(key) for key in baseline.manifest.get("action_keys", ()))
    export_action_keys = tuple(str(key) for key in workspace.export_manifest.get("action_keys", ()))
    action_dim = int(workspace.export_manifest.get("action_dim", 0))
    state_dim_per_key = int(workspace.export_manifest.get("state_dim_per_key", 9))
    expected_action_dim = (
        len(baseline_action_keys) * state_dim_per_key if baseline_action_keys else 0
    )
    return {
        "split_matches": bool(baseline_split == export_split),
        "action_keys_match": bool(baseline_action_keys == export_action_keys),
        "action_dim_matches": bool(expected_action_dim == action_dim),
        "baseline_action_keys": list(baseline_action_keys),
        "export_action_keys": list(export_action_keys),
        "expected_action_dim": int(expected_action_dim),
        "export_action_dim": int(action_dim),
    }


def _planner_config_from_lewm(config: LewmGuardConfig) -> PlannerSearchConfig:
    return planner_search_config_from_values(
        parameterization=str(config.planner_parameterization),
        num_samples=int(config.planner_num_samples),
        iterations=int(config.planner_iterations),
        elite_fraction=float(config.planner_elite_fraction),
        return_topk=int(config.planner_return_topk),
        noise_scale=float(config.planner_noise_scale),
        min_std_scale=float(config.planner_min_std_scale),
        std_decay=float(config.planner_std_decay),
        basis_rank=int(config.planner_basis_rank),
        seed=int(config.planner_seed),
    )


def run_policy_guard_lewm(config: LewmGuardConfig) -> Path:
    runtime_start = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    paths = BenchmarkPaths.from_env()
    output_root = Path(config.output_root or (paths.runs_root / "egodex" / "policy_guard_lewm"))

    if config.resume_dir is not None:
        output_dir = Path(config.resume_dir)
        if not output_dir.exists():
            raise FileNotFoundError(f"--resume-dir not found: {output_dir}")
        print(f"[guard] resuming into existing dir: {output_dir}", flush=True)
    else:
        output_dir = (
            output_root
            / str(config.split)
            / "wact_lewm_lookahead"
            / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "progress.jsonl"
    timing_path = output_dir / "timing.jsonl"
    timing_rows: list[dict[str, float]] = []
    done_window_ids, resumed = load_checkpoint(checkpoint_path)
    if done_window_ids:
        print(f"[guard] resuming: {len(done_window_ids)} windows already done", flush=True)

    baseline_run_dir = (
        Path(config.baseline_run_dir)
        if config.baseline_run_dir is not None
        else _resolve_latest_guard_run(config.split)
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
    candidate_run_dir = (
        Path(config.candidate_run_dir) if config.candidate_run_dir is not None else None
    )

    baseline = _load_guard_run(baseline_run_dir)
    workspace = _load_workspace(export_dir, pilot_dir)
    candidate = _load_guard_run(candidate_run_dir) if candidate_run_dir is not None else None

    windows_pkl = _resolve_windows_pkl(config, baseline)
    obs_len, pred_len = _resolve_obs_pred_lengths(config, baseline)
    alignment = _alignment_checks(baseline, workspace, expected_split=str(config.split))
    lewm_runtime = load_lewm_runtime(pilot_dir=workspace.pilot_dir, export_dir=workspace.export_dir)
    action_keys = tuple(str(key) for key in baseline.manifest.get("action_keys", ()))
    window_lookup = _windows_by_id(windows_pkl)
    raw_selected_window_ids = _selected_window_ids(
        baseline,
        candidate,
        LewmGuardConfig(**{**config.__dict__, "limit_windows": None}),
    )
    selected_window_ids = _filter_window_ids_to_export_coverage(
        raw_selected_window_ids,
        windows_by_id=window_lookup,
        runtime=lewm_runtime,
        obs_len=obs_len,
        pred_len=pred_len,
        limit_windows=config.limit_windows,
    )
    example_window_ids = (
        selected_window_ids[: int(config.max_examples)]
        if int(config.max_examples) > 0
        else list(selected_window_ids)
    )
    mode = str(config.mode)
    planner_enabled = mode in {"planner", "hybrid", "direct", "world_model"}
    world_model_only = mode == "world_model"
    candidate_world_model = mode == "candidate_world_model"
    planner_config = _planner_config_from_lewm(config) if planner_enabled else None
    policy_cfg = IndexedPolicyDataConfig(
        windows_pkl=str(windows_pkl),
        observation_keys=action_keys,
        action_keys=action_keys,
        obs_len=int(obs_len),
        pred_len=int(pred_len),
    )

    summary_rows: list[dict[str, Any]] = [
        {
            "row_type": "baseline_guard",
            "run_dir": str(baseline.run_dir),
            "selection_mode": str(baseline.manifest.get("selection_mode", "")),
            "candidate_source": str(baseline.manifest.get("candidate_source", "")),
            "act_selected_rate": float(baseline.metrics.get("act_selected_rate", 0.0)),
            "non_act_selected_rate": float(baseline.metrics.get("non_act_selected_rate", 0.0)),
            "selected_immediate_loss_total": float(
                baseline.metrics.get("selected_immediate_loss_total", 0.0)
            ),
            "selected_goal_l2": float(baseline.metrics.get("selected_goal_l2", 0.0)),
            "candidate_count_mean": float(baseline.metrics.get("candidate_count_mean", 0.0)),
            "candidate_count_max": int(baseline.metrics.get("candidate_count_max", 0)),
            "num_windows": int(baseline.metrics.get("num_windows", 0)),
        },
        {
            "row_type": "lewm_workspace",
            "export_dir": str(workspace.export_dir),
            "pilot_dir": str(workspace.pilot_dir),
            "num_episodes": int(workspace.export_manifest.get("num_episodes", 0)),
            "num_rows": int(workspace.export_manifest.get("num_rows", 0)),
            "action_dim": int(workspace.export_manifest.get("action_dim", 0)),
            "context_len": int(workspace.pilot_manifest.get("context_len", 0)),
            "planner_horizon": int(workspace.pilot_manifest.get("planner_horizon", 0)),
            "split_matches": bool(alignment["split_matches"]),
            "action_keys_match": bool(alignment["action_keys_match"]),
            "action_dim_matches": bool(alignment["action_dim_matches"]),
        },
    ]
    comparison_summary: dict[str, Any] = {
        "comparison_mode": "workspace_only",
        "baseline_window_count": int(len(baseline.decisions_by_window)),
        "candidate_window_count": int(len(candidate.decisions_by_window))
        if candidate is not None
        else 0,
        "requested_window_count": int(len(raw_selected_window_ids)),
        "export_covered_window_count": int(len(selected_window_ids)),
        "selected_window_count": int(len(selected_window_ids)),
        "baseline_run_dir": str(baseline.run_dir),
        "export_dir": str(workspace.export_dir),
        "pilot_dir": str(workspace.pilot_dir),
        "candidate_run_dir": (None if candidate_run_dir is None else str(candidate_run_dir)),
    }
    accumulators = LewmGuardAccumulators.from_resumed(resumed)
    loop_context = LewmGuardLoopContext(
        config=config,
        baseline=baseline,
        lewm_runtime=lewm_runtime,
        window_lookup=window_lookup,
        policy_cfg=policy_cfg,
        action_keys=action_keys,
        obs_len=obs_len,
        pred_len=pred_len,
        planner_enabled=planner_enabled,
        world_model_only=world_model_only,
        candidate_world_model=candidate_world_model,
        planner_config=planner_config,
    )

    total_windows = int(len(selected_window_ids))
    progress_every = max(1, int(config.progress_every))
    checkpoint_file = checkpoint_path.open("a", encoding="utf-8")
    timing_file = timing_path.open("a", encoding="utf-8")
    try:
        for window_id in selected_window_ids:
            if window_id in done_window_ids:
                continue
            timing_row = process_window(
                window_id,
                context=loop_context,
                accumulators=accumulators,
                checkpoint_file=checkpoint_file,
                timing_file=timing_file,
            )
            if timing_row is None:
                continue
            timing_rows.append(
                {key: value for key, value in timing_row.items() if isinstance(value, float)}
            )
            done_count = len(accumulators.act_costs)
            if done_count % progress_every == 0:
                elapsed = time.time() - runtime_start
                rate = done_count / max(elapsed, 1.0)
                remaining = (total_windows - done_count) / max(rate, 1e-9)
                print(
                    f"[guard] {done_count}/{total_windows} windows"
                    f" | {elapsed / 3600:.1f}h elapsed"
                    f" | ~{remaining / 3600:.1f}h remaining"
                    f" | {rate:.1f} win/s",
                    flush=True,
                )
    finally:
        checkpoint_file.close()
        timing_file.close()

    return finalize_guard_outputs(
        output_dir=output_dir,
        timing_path=timing_path,
        timing_rows=timing_rows,
        runtime_start=runtime_start,
        config=config,
        baseline=baseline,
        candidate=candidate,
        workspace=workspace,
        windows_pkl=windows_pkl,
        obs_len=obs_len,
        pred_len=pred_len,
        alignment=alignment,
        raw_selected_window_ids=raw_selected_window_ids,
        selected_window_ids=selected_window_ids,
        example_window_ids=example_window_ids,
        summary_rows=summary_rows,
        comparison_summary=comparison_summary,
        accumulators=accumulators,
        world_model_only=world_model_only,
        candidate_world_model=candidate_world_model,
    )
