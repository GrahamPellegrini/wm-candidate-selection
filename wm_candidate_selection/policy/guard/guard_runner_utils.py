from __future__ import annotations

from typing import Any

import numpy as np
import torch

from wm_candidate_selection.policy.guard.chunk_metrics import (
    aggregate_chunk_metrics,
    per_sample_chunk_metrics,
)
from wm_candidate_selection.policy.guard.guard_runner_config import GuardRunConfig, WindowContext
from wm_candidate_selection.policy.shared.transforms import se3_regression_metrics


def apply_selection_mode(
    *,
    candidates: list[tuple[str, str | None, np.ndarray]],
    scores: np.ndarray,
    score_data: dict[str, np.ndarray],
    config: GuardRunConfig,
) -> tuple[int, str]:
    """Return (selected_idx, override_reason) for this window."""
    mode = str(config.selection_mode)
    if mode not in {
        "best_score",
        "policy_only",
        "act_first_veto",
        "act_first_constrained",
        "world_model_only",
    }:
        raise ValueError(f"Unknown selection_mode: {mode}")

    policy_dev = score_data.get("policy_dev", np.zeros(len(candidates), dtype=np.float32))
    uncertainty = score_data.get("uncertainty_penalty", np.zeros(len(candidates), dtype=np.float32))
    order = np.argsort(-scores)
    eligible = (
        tuple(range(1 if mode == "world_model_only" else 0, len(candidates)))
        if config.eligible_candidate_indices is None
        else tuple(int(index) for index in config.eligible_candidate_indices)
    )
    if not eligible:
        raise ValueError("eligible_candidate_indices must not be empty")
    if len(set(eligible)) != len(eligible):
        raise ValueError(f"eligible_candidate_indices contains duplicates: {eligible}")
    if any(index < 0 or index >= len(candidates) for index in eligible):
        raise ValueError(
            f"eligible_candidate_indices {eligible} are invalid for {len(candidates)} candidates"
        )
    eligible_set = set(eligible)
    eligible_order = [int(index) for index in order if int(index) in eligible_set]

    if mode == "policy_only":
        if 0 not in eligible_set:
            raise ValueError("policy_only requires candidate index 0 to be eligible")
        return 0, "policy_only"

    if mode == "world_model_only":
        if 0 in eligible_set:
            raise ValueError("world_model_only excludes baseline candidate index 0")
        return eligible_order[0], "world_model_only_best_eligible"

    if mode == "best_score":
        selected_idx = eligible_order[0]
        reason = "best_score_act" if selected_idx == 0 else "best_score_non_act"
        return selected_idx, reason

    # act_first_veto / act_first_constrained
    if len(candidates) == 1:
        return 0, "only_one_candidate"
    selected_idx = 0
    reason = "act_best_score" if int(order[0]) == 0 else "margin_too_small"
    for idx in eligible_order:
        idx = int(idx)
        if idx == 0:
            continue
        if float(scores[idx] - scores[0]) < float(config.override_margin):
            reason = "margin_too_small"
            continue
        if float(policy_dev[idx]) > float(config.max_policy_deviation):
            reason = "deviation_too_large"
            continue
        if config.uncertainty_threshold is not None and float(uncertainty[idx]) > float(
            config.uncertainty_threshold
        ):
            reason = "uncertainty_too_high"
            continue
        selected_idx = idx
        reason = "override_non_act"
        break
    return selected_idx, reason


def build_decision_line(
    *,
    ctx: WindowContext,
    selected_idx: int,
    override_reason: str,
    scores: np.ndarray,
    score_data: dict[str, np.ndarray],
    base_metrics: dict[str, float],
    selected_metrics: dict[str, float],
    config: GuardRunConfig,
) -> dict[str, Any]:
    candidates = ctx.candidates
    eligible_indices = (
        list(range(1 if config.selection_mode == "world_model_only" else 0, len(candidates)))
        if config.eligible_candidate_indices is None
        else [int(index) for index in config.eligible_candidate_indices]
    )
    order = np.argsort(-scores)
    act_rank = int(np.where(order == 0)[0][0]) + 1 if 0 in order else 1
    best_non_act_idx = next((int(i) for i in order if int(i) != 0), 0)
    best_non_act_margin = (
        float(scores[best_non_act_idx] - scores[0]) if len(candidates) > 1 else 0.0
    )

    progress = score_data.get("progress", np.zeros(len(candidates), dtype=np.float32))
    support_penalty = score_data.get("support_penalty", np.zeros(len(candidates), dtype=np.float32))
    action_penalty = score_data.get("action_penalty", np.zeros(len(candidates), dtype=np.float32))
    policy_dev = score_data.get("policy_dev", np.zeros(len(candidates), dtype=np.float32))
    uncertainty = score_data.get("uncertainty_penalty", np.zeros(len(candidates), dtype=np.float32))
    norm_progress = score_data.get("norm_progress", np.zeros(len(candidates), dtype=np.float32))
    norm_support = score_data.get("norm_support", np.zeros(len(candidates), dtype=np.float32))
    norm_action = score_data.get("norm_action", np.zeros(len(candidates), dtype=np.float32))
    norm_dev = score_data.get("norm_dev", np.zeros(len(candidates), dtype=np.float32))
    norm_unc = score_data.get("norm_unc", np.zeros(len(candidates), dtype=np.float32))
    goal_dists = score_data.get("goal_dists", np.zeros(len(candidates), dtype=np.float32))

    row_metrics = {
        "current_goal_l2": float(
            score_data.get("current_goal_l2", np.array([0.0]))[0]
            if hasattr(score_data.get("current_goal_l2", 0.0), "__len__")
            else score_data.get("current_goal_l2", 0.0)
        ),
        "act_goal_l2": float(goal_dists[0]),
        "selected_goal_l2": float(goal_dists[selected_idx]),
        "act_progress": float(progress[0]),
        "selected_progress": float(progress[selected_idx]),
        "act_support_penalty": float(support_penalty[0]),
        "selected_support_penalty": float(support_penalty[selected_idx]),
        "act_action_ood": float(action_penalty[0]),
        "selected_action_ood": float(action_penalty[selected_idx]),
        "act_policy_deviation": float(policy_dev[0]),
        "selected_policy_deviation": float(policy_dev[selected_idx]),
        "act_transition_uncertainty": float(uncertainty[0]),
        "selected_transition_uncertainty": float(uncertainty[selected_idx]),
        "act_score": float(scores[0]),
        "selected_score": float(scores[selected_idx]),
        "act_immediate_loss_total": float(base_metrics.get("loss_total", 0.0)),
        "selected_immediate_loss_total": float(selected_metrics.get("loss_total", 0.0)),
        "act_immediate_translation_l2": float(base_metrics.get("translation_l2", 0.0)),
        "selected_immediate_translation_l2": float(selected_metrics.get("translation_l2", 0.0)),
        "act_immediate_endpoint_translation_l2": float(
            base_metrics.get("endpoint_translation_l2", 0.0)
        ),
        "selected_immediate_endpoint_translation_l2": float(
            selected_metrics.get("endpoint_translation_l2", 0.0)
        ),
        "act_immediate_rotation_deg_mean": float(base_metrics.get("rotation_deg_mean", 0.0)),
        "selected_immediate_rotation_deg_mean": float(
            selected_metrics.get("rotation_deg_mean", 0.0)
        ),
        "act_selected_source_count": int(len(candidates)),
        "selected_candidate_count": int(len(candidates)),
    }
    best_source, best_ref, best_chunk = candidates[selected_idx]

    return {
        "window_id": ctx.window_id,
        "meta": ctx.meta,
        "selection_mode": str(config.selection_mode),
        "selected_source": best_source,
        "selected_candidate_index": int(selected_idx),
        "selected_reference_window_id": best_ref,
        "act_rank": int(act_rank),
        "best_non_act_margin_over_act": float(best_non_act_margin),
        "override_reason": override_reason,
        "scores": {
            "sources": [source for source, _, _ in candidates],
            "values": [float(x) for x in scores.tolist()],
        },
        "candidate_decompositions": [
            {
                "source": source,
                "candidate_index": int(idx),
                "reference_window_id": ref,
                "score": float(scores[idx]),
                "raw": {
                    "progress": float(progress[idx]),
                    "support_penalty": float(support_penalty[idx]),
                    "action_ood": float(action_penalty[idx]),
                    "policy_deviation": float(policy_dev[idx]),
                    "transition_uncertainty": float(uncertainty[idx]),
                    "goal_l2": float(goal_dists[idx]),
                },
                "normalized": {
                    "progress": float(norm_progress[idx]),
                    "support_penalty": float(norm_support[idx]),
                    "action_ood": float(norm_action[idx]),
                    "policy_deviation": float(norm_dev[idx]),
                    "transition_uncertainty": float(norm_unc[idx]),
                },
                "delta_vs_act": {
                    "progress_gain": float(progress[idx] - progress[0]),
                    "support_increase": float(support_penalty[idx] - support_penalty[0]),
                    "action_ood_increase": float(action_penalty[idx] - action_penalty[0]),
                    "policy_deviation_increase": float(policy_dev[idx] - policy_dev[0]),
                    "uncertainty_increase": float(uncertainty[idx] - uncertainty[0]),
                    "score_margin_over_act": float(scores[idx] - scores[0]),
                },
            }
            for idx, (source, ref, _) in enumerate(candidates)
            if idx in eligible_indices
        ],
        "metrics": row_metrics,
        "act_action_chunk": np.asarray(candidates[0][2], dtype=np.float32).tolist(),
        "selected_action_chunk": np.asarray(best_chunk, dtype=np.float32).tolist(),
    }


def compute_window_metrics(
    chunk: np.ndarray,
    tgt_tf: np.ndarray,
    action_keys: tuple[str, ...],
) -> dict[str, float]:
    chunk_t = torch.from_numpy(chunk).unsqueeze(0).float()
    tgt_t = torch.from_numpy(tgt_tf).unsqueeze(0).float()
    regression = se3_regression_metrics(chunk_t, tgt_t, action_keys=action_keys)
    per_sample = aggregate_chunk_metrics(
        per_sample_chunk_metrics(chunk_t, tgt_t, action_keys=action_keys)
    )
    # Both dicts carry translation_l2 and rotation_deg_mean under different conventions.
    # The per-sample values are what the guard and the oracle evaluator report, so they win ,
    # but the collision used to happen silently via .update(), leaving one dict holding two
    # metric conventions. Keep the discarded regression values under an explicit prefix.
    metrics: dict[str, float] = {}
    for key, value in regression.items():
        metrics[f"se3_regression_{key}" if key in per_sample else key] = float(value)
    metrics.update({key: float(value) for key, value in per_sample.items()})
    return metrics
