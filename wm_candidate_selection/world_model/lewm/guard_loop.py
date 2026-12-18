from __future__ import annotations

import json
import time
from typing import IO, Any

import numpy as np

from wm_candidate_selection.policy.guard.chunk_metrics import (
    aggregate_chunk_metrics,
    per_sample_chunk_metrics,
)
from wm_candidate_selection.policy.shared.data import future_action_chunk_from_window
from wm_candidate_selection.world_model.lewm.guard_checkpoint import checkpoint_record
from wm_candidate_selection.world_model.lewm.guard_loop_config import (
    LewmGuardAccumulators,
    LewmGuardLoopContext,
    WindowSelectionResult,
)
from wm_candidate_selection.world_model.lewm.guard_loop_utils import (
    batched_metrics,
    candidate_chunks_from_baseline_decision,
    jsonable_planner_stats,
    world_model_planner_config,
)
from wm_candidate_selection.world_model.lewm.runtime import (
    align_window_to_export,
    neutral_seed_action_chunk,
    plan_export_window_candidates,
    score_export_window_candidates,
)


def _evaluate_window_selection(
    *,
    context: LewmGuardLoopContext,
    baseline_payload: Any,
    act_chunk: np.ndarray,
    selected_chunk: np.ndarray,
    act_cost: float,
    selected_cost: float,
    task: str,
    episode_id: str,
    t0: int,
    window_id: str,
) -> WindowSelectionResult | None:
    candidate_rows = candidate_chunks_from_baseline_decision(
        baseline_payload=baseline_payload,
        windows_by_id=context.window_lookup,
        cfg=context.policy_cfg,
    )
    if not candidate_rows:
        return None

    planner_stats: dict[str, float] = {}
    if context.planner_enabled:
        support_rows = [row for row in candidate_rows if str(row.get("source", "")) != "act"]
        anchor_chunks = None
        support_consensus_chunk = None
        planner_base_chunk = np.asarray(act_chunk, dtype=np.float32)
        planner_config_for_window = context.planner_config
        if context.world_model_only:
            planner_base_chunk = neutral_seed_action_chunk(
                pred_len=int(act_chunk.shape[0]),
                action_dim=int(act_chunk.shape[1]),
            )
            planner_config_for_window = world_model_planner_config(context.config)
        elif support_rows:
            anchor_chunks = np.stack(
                [np.asarray(row["chunk"], dtype=np.float32) for row in support_rows], axis=0
            )
            support_consensus_chunk = np.mean(anchor_chunks, axis=0, dtype=np.float32)
        elif str(context.planner_config.parameterization) == "support_mix":
            planner_config_for_window = world_model_planner_config(context.config)
        if context.world_model_only:
            anchor_chunks = None
            support_consensus_chunk = None
        planned_chunks, planned_scores, planner_stats = plan_export_window_candidates(
            context.lewm_runtime,
            task=task,
            episode_id=episode_id,
            t0=t0,
            obs_len=context.obs_len,
            pred_len=context.pred_len,
            base_chunk=planner_base_chunk,
            planner_config=planner_config_for_window,
            anchor_chunks=anchor_chunks,
            window_id=window_id,
            deviation_penalty_weight=(
                0.0 if context.world_model_only else float(context.config.deviation_penalty_weight)
            ),
            support_consensus_chunk=support_consensus_chunk,
            support_penalty_weight=(
                0.0 if context.world_model_only else float(context.config.support_penalty_weight)
            ),
            rollout_prefix_steps=(
                int(context.config.rollout_prefix_steps) if context.world_model_only else 1
            ),
            rollout_discount=float(context.config.rollout_discount),
        )
        planner_rows = [
            {
                "source": f"planner_{idx}",
                "reference_window_id": None,
                "chunk": np.asarray(chunk, dtype=np.float32),
                "planner_score": float(planned_scores[idx])
                if idx < len(planned_scores)
                else float("nan"),
            }
            for idx, chunk in enumerate(planned_chunks)
        ]
        mode = str(context.config.mode)
        if context.world_model_only:
            candidate_rows = planner_rows
        elif mode == "planner":
            candidate_rows = [
                {
                    "source": "act",
                    "reference_window_id": None,
                    "chunk": np.asarray(act_chunk, dtype=np.float32),
                }
            ] + planner_rows
        elif mode in {"hybrid", "direct"}:
            existing_sources = {str(row.get("source", "")) for row in candidate_rows}
            for row in planner_rows:
                if str(row["source"]) not in existing_sources:
                    candidate_rows.append(row)
        if context.world_model_only and not planner_rows:
            raise RuntimeError("world_model mode requires planner-generated candidates")
    elif context.candidate_world_model:
        candidate_rows = [row for row in candidate_rows if str(row.get("source", "")) != "act"]
        if not candidate_rows:
            return None

    candidate_costs = score_export_window_candidates(
        context.lewm_runtime,
        task=task,
        episode_id=episode_id,
        t0=t0,
        obs_len=context.obs_len,
        pred_len=context.pred_len,
        candidate_chunks=[row["chunk"] for row in candidate_rows],
        rollout_prefix_steps=(
            int(context.config.rollout_prefix_steps)
            if (context.world_model_only or context.candidate_world_model)
            else 1
        ),
        rollout_discount=float(context.config.rollout_discount),
    )
    if (
        (not context.world_model_only)
        and (not context.candidate_world_model)
        and float(context.config.deviation_penalty_weight) > 0.0
    ):
        deviation_penalties = np.asarray(
            [
                float(np.mean(np.square(np.asarray(row["chunk"], dtype=np.float32) - act_chunk)))
                for row in candidate_rows
            ],
            dtype=np.float32,
        )
        candidate_costs = (
            np.asarray(candidate_costs, dtype=np.float32)
            + float(context.config.deviation_penalty_weight) * deviation_penalties
        )
    if (
        (not context.world_model_only)
        and (not context.candidate_world_model)
        and float(context.config.support_penalty_weight) > 0.0
    ):
        support_rows = [row for row in candidate_rows if str(row.get("source", "")) != "act"]
        if support_rows:
            support_consensus_chunk = np.mean(
                np.stack(
                    [np.asarray(row["chunk"], dtype=np.float32) for row in support_rows], axis=0
                ),
                axis=0,
                dtype=np.float32,
            )
            support_penalties = np.asarray(
                [
                    float(
                        np.mean(
                            np.square(
                                np.asarray(row["chunk"], dtype=np.float32) - support_consensus_chunk
                            )
                        )
                    )
                    for row in candidate_rows
                ],
                dtype=np.float32,
            )
            candidate_costs = (
                np.asarray(candidate_costs, dtype=np.float32)
                + float(context.config.support_penalty_weight) * support_penalties
            )

    best_idx = int(np.argmin(candidate_costs))
    best_row = candidate_rows[best_idx]
    best_source = str(best_row["source"])
    best_cost = float(candidate_costs[best_idx])
    baseline_selected_source = str(baseline_payload.get("selected_source", ""))
    baseline_selected_reference_window_id = baseline_payload.get("selected_reference_window_id")
    mode = str(context.config.mode)
    if context.world_model_only or context.candidate_world_model:
        reference_source = baseline_selected_source
        reference_reference_window_id = baseline_selected_reference_window_id
        reference_cost = selected_cost
        reference_chunk = np.asarray(selected_chunk, dtype=np.float32)
    elif mode in {"planner", "hybrid"}:
        reference_source = "act"
        reference_reference_window_id = None
        reference_cost = act_cost
        reference_chunk = np.asarray(act_chunk, dtype=np.float32)
    else:
        reference_source = baseline_selected_source
        reference_reference_window_id = baseline_selected_reference_window_id
        reference_cost = selected_cost
        reference_chunk = np.asarray(selected_chunk, dtype=np.float32)
    margin_over_baseline = float(reference_cost - best_cost)
    use_lewm_override = bool(
        context.world_model_only
        or context.candidate_world_model
        or mode == "direct"
        or (
            best_source != reference_source
            and margin_over_baseline > float(context.config.override_margin)
        )
    )
    return WindowSelectionResult(
        candidate_rows=candidate_rows,
        candidate_costs=np.asarray(candidate_costs, dtype=np.float32),
        planner_stats=planner_stats,
        best_row=best_row,
        best_source=best_source,
        best_cost=best_cost,
        reference_source=reference_source,
        reference_reference_window_id=reference_reference_window_id,
        reference_cost=reference_cost,
        reference_chunk=reference_chunk,
        margin_over_baseline=margin_over_baseline,
        use_lewm_override=use_lewm_override,
        chosen_source=(best_source if use_lewm_override else reference_source),
        chosen_cost=(best_cost if use_lewm_override else reference_cost),
    )


def process_window(
    window_id: str,
    *,
    context: LewmGuardLoopContext,
    accumulators: LewmGuardAccumulators,
    checkpoint_file: IO[str],
    timing_file: IO[str],
) -> dict[str, float] | None:
    baseline_payload = context.baseline.decisions_by_window.get(window_id)
    if baseline_payload is None:
        return None
    meta = baseline_payload.get("meta", {})
    window_from_id = context.window_lookup.get(window_id)
    parts = str(window_id).rsplit("/", 2)
    fallback_task = str(getattr(window_from_id, "task", parts[0] if len(parts) == 3 else ""))
    fallback_episode_id = str(
        getattr(window_from_id, "episode_id", parts[1] if len(parts) == 3 else "")
    )
    fallback_t0 = int(
        getattr(window_from_id, "t0", parts[2] if len(parts) == 3 and parts[2].isdigit() else -1)
    )
    task = str(meta.get("task") or fallback_task)
    episode_id = str(meta.get("episode_id") or fallback_episode_id)
    t0 = int(meta.get("t0", fallback_t0))
    if "t0" not in meta or "task" not in meta or "episode_id" not in meta:
        meta = {**meta, "task": task, "episode_id": episode_id, "t0": t0, "window_id": window_id}
    aligned = align_window_to_export(
        context.lewm_runtime,
        task=task,
        episode_id=episode_id,
        t0=t0,
        obs_len=context.obs_len,
        pred_len=context.pred_len,
    )
    if aligned is None:
        return None
    act_chunk = np.asarray(baseline_payload.get("act_action_chunk", ()), dtype=np.float32)
    selected_chunk = np.asarray(baseline_payload.get("selected_action_chunk", ()), dtype=np.float32)
    if act_chunk.size == 0 or selected_chunk.size == 0:
        return None

    candidate_rows: list[dict[str, Any]] = []
    chosen_metrics: dict[str, Any] = {}
    act_metrics: dict[str, Any] = {}
    baseline_metrics: dict[str, Any] = {}
    chosen_source = ""
    reference_source = ""
    chosen_cost = 0.0
    use_lewm_override = False
    best_cost = 0.0
    margin_over_baseline = 0.0
    current_window = None
    mode = str(context.config.mode)
    baseline_selected_source = str(baseline_payload.get("selected_source", ""))

    scoring_start = time.perf_counter()
    costs = score_export_window_candidates(
        context.lewm_runtime,
        task=task,
        episode_id=episode_id,
        t0=t0,
        obs_len=context.obs_len,
        pred_len=context.pred_len,
        candidate_chunks=[act_chunk, selected_chunk],
    )
    scoring_ms = round((time.perf_counter() - scoring_start) * 1000.0, 3)
    act_cost = float(costs[0])
    selected_cost = float(costs[1])
    accumulators.act_costs.append(act_cost)
    accumulators.selected_costs.append(selected_cost)
    if selected_cost < act_cost:
        accumulators.wins += 1
    accumulators.lewm_cost_rows.append(
        {
            "row_type": "lewm_cost_compare",
            "window_id": window_id,
            "task": task,
            "episode_id": episode_id,
            "t0": t0,
            "selected_source": str(baseline_payload.get("selected_source", "")),
            "lewm_act_cost": act_cost,
            "lewm_selected_cost": selected_cost,
            "lewm_selected_beats_act": bool(selected_cost < act_cost),
        }
    )
    selection = _evaluate_window_selection(
        context=context,
        baseline_payload=baseline_payload,
        act_chunk=act_chunk,
        selected_chunk=selected_chunk,
        act_cost=act_cost,
        selected_cost=selected_cost,
        task=task,
        episode_id=episode_id,
        t0=t0,
        window_id=window_id,
    )

    if selection is not None:
        candidate_rows = selection.candidate_rows
        planner_stats = selection.planner_stats
        best_row = selection.best_row
        best_source = selection.best_source
        best_cost = selection.best_cost
        reference_source = selection.reference_source
        reference_reference_window_id = selection.reference_reference_window_id
        reference_cost = selection.reference_cost
        reference_chunk = selection.reference_chunk
        margin_over_baseline = selection.margin_over_baseline
        use_lewm_override = selection.use_lewm_override
        chosen_source = selection.chosen_source
        chosen_cost = selection.chosen_cost
        candidate_costs = selection.candidate_costs
        accumulators.lewm_candidate_count_rows.append(int(len(candidate_rows)))
        accumulators.best_costs.append(best_cost)
        accumulators.lewm_margin_over_baseline.append(margin_over_baseline)
        accumulators.lewm_selected_counts[chosen_source] = (
            accumulators.lewm_selected_counts.get(chosen_source, 0) + 1
        )
        if use_lewm_override:
            accumulators.lewm_selected_counts["__override__"] = (
                accumulators.lewm_selected_counts.get("__override__", 0) + 1
            )
            accumulators.chosen_override_count += 1
        current_window = window_from_id
        chosen_metrics = {"translation_l2": float("nan"), "rotation_deg_mean": float("nan")}
        act_metrics = {"translation_l2": float("nan"), "rotation_deg_mean": float("nan")}
        baseline_metrics = {"translation_l2": float("nan"), "rotation_deg_mean": float("nan")}
        if current_window is not None:
            _, tgt_tf = future_action_chunk_from_window(current_window, context.policy_cfg)
            chosen_chunk = (
                np.asarray(best_row["chunk"], dtype=np.float32)
                if use_lewm_override
                else reference_chunk
            )
            chosen_metrics = aggregate_chunk_metrics(
                per_sample_chunk_metrics(chosen_chunk, tgt_tf, action_keys=context.action_keys)
            )
            act_metrics = aggregate_chunk_metrics(
                per_sample_chunk_metrics(act_chunk, tgt_tf, action_keys=context.action_keys)
            )
            baseline_metrics = aggregate_chunk_metrics(
                per_sample_chunk_metrics(selected_chunk, tgt_tf, action_keys=context.action_keys)
            )
            selected_eval = batched_metrics(chosen_chunk, tgt_tf, context.action_keys)
            act_eval = batched_metrics(act_chunk, tgt_tf, context.action_keys)
            accumulators.lewm_metric_rows.append(chosen_metrics)
            accumulators.act_metric_rows.append(act_metrics)
            accumulators.baseline_metric_rows.append(baseline_metrics)
            decomp_lookup = {
                str(item.get("source", "")): item
                for item in baseline_payload.get("candidate_decompositions", ())
            }
            chosen_decomp = decomp_lookup.get(chosen_source, {}) if chosen_source != "act" else {}
            chosen_selected_metrics = (
                baseline_payload.get("metrics", {})
                if chosen_source == "act"
                else chosen_decomp.get("raw", {})
            )
            if (
                context.world_model_only or context.candidate_world_model
            ) and chosen_source != "act":
                chosen_selected_metrics = {
                    "goal_l2": float(chosen_metrics["translation_l2"]),
                    "progress": float("nan"),
                    "support_penalty": 0.0,
                    "action_ood": 0.0,
                    "policy_deviation": 0.0,
                    "transition_uncertainty": 0.0,
                }
            accumulators.emitted_candidate_rows.append(
                {
                    "window_id": window_id,
                    "meta": meta,
                    "selection_mode": (
                        "lewm_world_model_only_best_cost"
                        if context.world_model_only
                        else "lewm_candidate_world_model_best_cost"
                        if context.candidate_world_model
                        else "lewm_direct_best_cost"
                        if mode == "direct"
                        else "lewm_thresholded_override"
                        if float(context.config.override_margin) > 0.0
                        else "lewm_best_cost"
                    ),
                    "selected_source": chosen_source,
                    "selected_reference_window_id": (
                        best_row.get("reference_window_id")
                        if use_lewm_override
                        else reference_reference_window_id
                    ),
                    "act_rank": int(baseline_payload.get("act_rank", 1)),
                    "best_non_act_margin_over_act": float(best_cost - act_cost),
                    "best_margin_over_baseline": margin_over_baseline,
                    "override_margin_threshold": float(context.config.override_margin),
                    "override_applied": bool(chosen_source != reference_source),
                    "override_reason": (
                        "lewm_world_model_only_best_cost"
                        if context.world_model_only
                        else "lewm_candidate_world_model_best_cost"
                        if context.candidate_world_model
                        else "lewm_direct_best_cost"
                        if mode == "direct" and chosen_source != reference_source
                        else "lewm_margin_gate"
                        if chosen_source != reference_source
                        else "kept_baseline"
                    ),
                    "scores": {
                        "sources": [str(row["source"]) for row in candidate_rows],
                        "values": [float(x) for x in candidate_costs.tolist()],
                    },
                    "planner": jsonable_planner_stats(planner_stats),
                    "metrics": {
                        "current_goal_l2": float(
                            baseline_payload.get("metrics", {}).get("current_goal_l2", np.nan)
                        ),
                        "act_goal_l2": float(
                            baseline_payload.get("metrics", {}).get("act_goal_l2", np.nan)
                        ),
                        "selected_goal_l2": float(
                            chosen_selected_metrics.get(
                                "goal_l2",
                                baseline_payload.get("metrics", {}).get(
                                    "act_goal_l2"
                                    if mode in {"planner", "direct"}
                                    or context.world_model_only
                                    or context.candidate_world_model
                                    else "selected_goal_l2",
                                    np.nan,
                                ),
                            )
                        ),
                        "act_progress": float(
                            baseline_payload.get("metrics", {}).get("act_progress", np.nan)
                        ),
                        "selected_progress": float(
                            chosen_selected_metrics.get(
                                "progress",
                                baseline_payload.get("metrics", {}).get(
                                    "act_progress"
                                    if mode in {"planner", "direct"}
                                    or context.world_model_only
                                    or context.candidate_world_model
                                    else "selected_progress",
                                    np.nan,
                                ),
                            )
                        ),
                        "act_support_penalty": float(
                            baseline_payload.get("metrics", {}).get("act_support_penalty", np.nan)
                        ),
                        "selected_support_penalty": float(
                            chosen_selected_metrics.get(
                                "support_penalty",
                                baseline_payload.get("metrics", {}).get(
                                    "act_support_penalty"
                                    if mode in {"planner", "direct"}
                                    or context.world_model_only
                                    or context.candidate_world_model
                                    else "selected_support_penalty",
                                    np.nan,
                                ),
                            )
                        ),
                        "act_action_ood": float(
                            baseline_payload.get("metrics", {}).get("act_action_ood", np.nan)
                        ),
                        "selected_action_ood": float(
                            chosen_selected_metrics.get(
                                "action_ood",
                                baseline_payload.get("metrics", {}).get(
                                    "act_action_ood"
                                    if mode in {"planner", "direct"}
                                    or context.world_model_only
                                    or context.candidate_world_model
                                    else "selected_action_ood",
                                    np.nan,
                                ),
                            )
                        ),
                        "act_policy_deviation": float(
                            baseline_payload.get("metrics", {}).get("act_policy_deviation", 0.0)
                        ),
                        "selected_policy_deviation": float(
                            chosen_selected_metrics.get(
                                "policy_deviation",
                                baseline_payload.get("metrics", {}).get(
                                    "act_policy_deviation"
                                    if mode in {"planner", "direct"}
                                    or context.world_model_only
                                    or context.candidate_world_model
                                    else "selected_policy_deviation",
                                    0.0,
                                ),
                            )
                        ),
                        "act_transition_uncertainty": float(
                            baseline_payload.get("metrics", {}).get(
                                "act_transition_uncertainty", 0.0
                            )
                        ),
                        "selected_transition_uncertainty": float(
                            chosen_selected_metrics.get(
                                "transition_uncertainty",
                                baseline_payload.get("metrics", {}).get(
                                    "act_transition_uncertainty"
                                    if mode in {"planner", "direct"}
                                    or context.world_model_only
                                    or context.candidate_world_model
                                    else "selected_transition_uncertainty",
                                    0.0,
                                ),
                            )
                        ),
                        "act_score": float(-act_cost),
                        "selected_score": float(-chosen_cost),
                        "act_immediate_loss_total": float(act_eval["loss_total"]),
                        "selected_immediate_loss_total": float(selected_eval["loss_total"]),
                        "act_immediate_translation_l2": float(act_eval["translation_l2"]),
                        "selected_immediate_translation_l2": float(selected_eval["translation_l2"]),
                    },
                    "act_action_chunk": np.asarray(act_chunk, dtype=np.float32).tolist(),
                    "selected_action_chunk": chosen_chunk.tolist(),
                }
            )
        if chosen_source != "act":
            accumulators.choice_non_act += 1
        if chosen_source == reference_source:
            accumulators.choice_matches_baseline += 1
        if chosen_cost < act_cost:
            accumulators.choice_beats_act += 1
        accumulators.lewm_choice_rows.append(
            {
                "row_type": "lewm_choice_compare",
                "window_id": window_id,
                "task": task,
                "episode_id": episode_id,
                "t0": t0,
                "baseline_selected_source": baseline_selected_source,
                "lewm_best_source": best_source,
                "lewm_best_reference_window_id": best_row.get("reference_window_id"),
                "lewm_best_cost": best_cost,
                "planner_parameterization": (
                    None
                    if context.planner_config is None
                    else str(context.planner_config.parameterization)
                ),
                "baseline_selected_cost": reference_cost,
                "lewm_margin_over_baseline": margin_over_baseline,
                "lewm_override_applied": use_lewm_override,
                "final_source": chosen_source,
                "lewm_act_cost": act_cost,
                **(jsonable_planner_stats(planner_stats) if planner_stats else {}),
                "lewm_choice_matches_baseline": bool(chosen_source == reference_source),
                "lewm_choice_beats_act": bool(chosen_cost < act_cost),
                "lewm_best_translation_l2": (
                    float(chosen_metrics["translation_l2"])
                    if current_window is not None
                    else np.nan
                ),
                "act_translation_l2": (
                    float(act_metrics["translation_l2"]) if current_window is not None else np.nan
                ),
                "baseline_selected_translation_l2": (
                    float(baseline_metrics["translation_l2"])
                    if current_window is not None
                    else np.nan
                ),
            }
        )

    has_candidate = bool(candidate_rows)
    checkpoint_file.write(
        checkpoint_record(
            window_id,
            act_cost=act_cost,
            selected_cost=selected_cost,
            cost_row=(
                accumulators.lewm_cost_rows[-1]
                if accumulators.lewm_cost_rows
                and accumulators.lewm_cost_rows[-1].get("window_id") == window_id
                else None
            ),
            candidate_count=(int(len(candidate_rows)) if has_candidate else None),
            best_cost=(best_cost if has_candidate else None),
            margin_over_baseline=(margin_over_baseline if has_candidate else None),
            chosen_source=(chosen_source if has_candidate else None),
            reference_source=(reference_source if has_candidate else None),
            chosen_cost=(chosen_cost if has_candidate else None),
            use_lewm_override=(use_lewm_override if has_candidate else None),
            chosen_metrics=(
                chosen_metrics if has_candidate and current_window is not None else None
            ),
            act_metrics=(act_metrics if has_candidate and current_window is not None else None),
            baseline_metrics=(
                baseline_metrics if has_candidate and current_window is not None else None
            ),
            has_window=(current_window is not None),
            choice_row=(
                accumulators.lewm_choice_rows[-1]
                if has_candidate
                and accumulators.lewm_choice_rows
                and accumulators.lewm_choice_rows[-1].get("window_id") == window_id
                else None
            ),
            emitted_row=(
                accumulators.emitted_candidate_rows[-1]
                if has_candidate
                and accumulators.emitted_candidate_rows
                and accumulators.emitted_candidate_rows[-1].get("window_id") == window_id
                else None
            ),
        )
        + "\n"
    )
    checkpoint_file.flush()
    timing_row = {"window_id": window_id, "scoring_ms": scoring_ms, "total_ms": scoring_ms}
    timing_file.write(json.dumps(timing_row) + "\n")
    return {key: value for key, value in timing_row.items() if isinstance(value, float)}
