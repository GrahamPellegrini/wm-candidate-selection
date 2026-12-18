"""Historical lookahead score, including its RMS action penalty.

This differs from the generic action-head scorer's mean absolute penalty.
Keep both calculations for exact scientific parity with the source.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from wm_candidate_selection.world_model.scorer_base import nearest_latent_dist, normalize_term
from wm_candidate_selection.world_model.vjepa2_ac.action_repr import (
    ActionConditioningSpec,
    summarize_policy_chunk,
)


def action_ood(summary_action, mean, std):
    z = (summary_action - mean) / np.maximum(std, 1e-6)
    return float(np.sqrt(np.mean(np.square(z))))


def score_candidate_pool(
    *,
    current_latent: np.ndarray,
    current_state: np.ndarray,
    current_mask: np.ndarray,
    goal_latent: np.ndarray | None,
    candidates: Sequence[tuple[str, str | None, np.ndarray]],
    support_latents: np.ndarray,
    summary_mean: np.ndarray,
    summary_std: np.ndarray,
    adapter: Any,
    action_spec: ActionConditioningSpec,
    resolved: Any,
) -> dict[str, np.ndarray]:
    summary_actions = np.stack(
        [
            summarize_policy_chunk(
                current_state=current_state, action_chunk=candidate_chunk, spec=action_spec
            )
            for _, _, candidate_chunk in candidates
        ],
        axis=0,
    ).astype(np.float32, copy=False)
    pred_latents, transition_uncertainty = adapter.predict_next_latent_batch_with_uncertainty(
        latent_t=np.repeat(current_latent.reshape(1, -1), repeats=len(candidates), axis=0),
        action_delta=summary_actions,
        mask_vec=np.repeat(current_mask.reshape(1, -1), repeats=len(candidates), axis=0),
    )
    rollout_steps = max(1, int(resolved.rollout_steps))
    rollout_discount = float(resolved.rollout_discount)
    support_penalty = np.asarray(
        [nearest_latent_dist(pred_latents[idx], support_latents) for idx in range(len(candidates))],
        dtype=np.float32,
    )
    uncertainty_penalty = np.asarray(transition_uncertainty, dtype=np.float32).reshape(-1)
    terminal_latents = np.array(pred_latents, dtype=np.float32, copy=True)
    if rollout_steps > 1:
        latent_step = np.array(pred_latents, dtype=np.float32, copy=True)
        repeated_mask = np.repeat(current_mask.reshape(1, -1), repeats=len(candidates), axis=0)
        accum_support = support_penalty.astype(np.float32, copy=True)
        accum_uncertainty = uncertainty_penalty.astype(np.float32, copy=True)
        total_weight = 1.0
        step_weight = 1.0
        for _ in range(1, rollout_steps):
            next_latents, next_uncertainty = adapter.predict_next_latent_batch_with_uncertainty(
                latent_t=latent_step,
                action_delta=summary_actions,
                mask_vec=repeated_mask,
            )
            latent_step = np.array(next_latents, dtype=np.float32, copy=True)
            step_weight *= rollout_discount
            total_weight += step_weight
            accum_support += step_weight * np.asarray(
                [
                    nearest_latent_dist(latent_step[idx], support_latents)
                    for idx in range(len(candidates))
                ],
                dtype=np.float32,
            )
            accum_uncertainty += step_weight * np.asarray(
                next_uncertainty, dtype=np.float32
            ).reshape(-1)
        terminal_latents = latent_step
        support_penalty = (accum_support / max(total_weight, 1e-6)).astype(np.float32, copy=False)
        uncertainty_penalty = (accum_uncertainty / max(total_weight, 1e-6)).astype(
            np.float32, copy=False
        )

    if goal_latent is None:
        current_goal_l2 = 0.0
        goal_dists = np.zeros((len(candidates),), dtype=np.float32)
        progress = np.zeros((len(candidates),), dtype=np.float32)
    else:
        current_goal_l2 = float(np.linalg.norm(current_latent - goal_latent))
        goal_dists = np.sqrt(
            np.square(terminal_latents - goal_latent.reshape(1, -1)).sum(axis=1)
        ).astype(np.float32, copy=False)
        progress = (current_goal_l2 - goal_dists).astype(np.float32, copy=False)
    action_penalty = np.asarray(
        [
            action_ood(summary_actions[idx], summary_mean, summary_std)
            for idx in range(len(candidates))
        ],
        dtype=np.float32,
    )
    policy_dev = np.asarray(
        [
            float(np.sqrt(np.mean(np.square(candidate_chunk - candidates[0][2]))))
            for _, _, candidate_chunk in candidates
        ],
        dtype=np.float32,
    )
    norm_progress = normalize_term("progress", progress, resolved.term_calibration)
    norm_support = normalize_term("support_penalty", support_penalty, resolved.term_calibration)
    norm_action = normalize_term("action_ood", action_penalty, resolved.term_calibration)
    norm_dev = normalize_term("policy_deviation", policy_dev, resolved.term_calibration)
    norm_unc = normalize_term(
        "transition_uncertainty", uncertainty_penalty, resolved.term_calibration
    )

    scores = (
        (float(resolved.goal_weight) * norm_progress)
        - (float(resolved.support_weight) * norm_support)
        - (float(resolved.action_ood_weight) * norm_action)
        - (float(resolved.policy_deviation_weight) * norm_dev)
        - (float(resolved.uncertainty_weight) * norm_unc)
    ).astype(np.float32, copy=False)

    return {
        "current_goal_l2": np.asarray([current_goal_l2], dtype=np.float32),
        "goal_dists": goal_dists,
        "progress": progress,
        "support_penalty": support_penalty,
        "action_penalty": action_penalty,
        "policy_dev": policy_dev,
        "uncertainty_penalty": uncertainty_penalty,
        "norm_progress": norm_progress,
        "norm_support": norm_support,
        "norm_action": norm_action,
        "norm_dev": norm_dev,
        "norm_unc": norm_unc,
        "scores": scores,
    }
