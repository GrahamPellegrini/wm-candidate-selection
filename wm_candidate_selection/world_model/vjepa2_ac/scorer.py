from __future__ import annotations

from typing import Any

import numpy as np

from wm_candidate_selection.world_model.scorer_base import (
    GOAL_CONDITIONAL_ACCESS,
    action_ood,
    nearest_latent_dist_batch,
    normalize_term,
)
from wm_candidate_selection.world_model.vjepa2_ac.act_adapter import ActWorldModelAdapter
from wm_candidate_selection.world_model.vjepa2_ac.action_repr import (
    ActionConditioningSpec,
    summarize_policy_chunk,
)


class Vjepa2ActionHeadScorer:
    """Score action candidates using the V-JEPA2 + action head."""

    def __init__(
        self,
        *,
        adapter: ActWorldModelAdapter,
        action_spec: ActionConditioningSpec,
        summary_mean: np.ndarray,
        summary_std: np.ndarray,
    ) -> None:
        self._adapter = adapter
        self._spec = action_spec
        self._summary_mean = np.asarray(summary_mean, dtype=np.float32)
        self._summary_std = np.asarray(summary_std, dtype=np.float32)
        self._term_acc: dict[str, list[float]] = {
            "progress": [],
            "support_penalty": [],
            "action_ood": [],
            "policy_deviation": [],
            "transition_uncertainty": [],
        }

    def get_term_accumulator(self) -> dict[str, list[float]]:
        return self._term_acc

    def information_access(self):
        return GOAL_CONDITIONAL_ACCESS

    def wm_family(self) -> str:
        return "vjepa2_ac"

    def score_candidates(
        self,
        *,
        current_latent: np.ndarray,
        candidates: list[tuple[str, str | None, np.ndarray]],
        support_latents: np.ndarray,
        current_state: np.ndarray,
        current_mask: np.ndarray,
        goal_latent: np.ndarray | None,
        config: Any,
    ) -> dict[str, np.ndarray]:
        rollout_steps = max(1, int(getattr(config, "rollout_steps", 1)))
        rollout_discount = float(getattr(config, "rollout_discount", 0.75))
        goal_weight = float(getattr(config, "goal_weight", 1.0))
        support_weight = float(getattr(config, "support_weight", 0.25))
        action_ood_weight = float(getattr(config, "action_ood_weight", 0.1))
        policy_dev_weight = float(getattr(config, "policy_deviation_weight", 0.05))
        uncertainty_weight = float(getattr(config, "uncertainty_weight", 0.0))
        term_calibration = getattr(config, "term_calibration", None)

        summary_actions = np.stack(
            [
                summarize_policy_chunk(
                    current_state=current_state,
                    action_chunk=candidate_chunk,
                    spec=self._spec,
                )
                for _, _, candidate_chunk in candidates
            ],
            axis=0,
        ).astype(np.float32, copy=False)

        mask_dim = int(self._adapter.config.mask_dim)
        raw_mask = np.asarray(current_mask, dtype=np.float32).reshape(-1)
        canonical_mask = np.zeros(mask_dim, dtype=np.float32)
        canonical_mask[: min(len(raw_mask), mask_dim)] = raw_mask[: min(len(raw_mask), mask_dim)]
        repeated_mask = np.repeat(canonical_mask.reshape(1, -1), repeats=len(candidates), axis=0)

        pred_latents, transition_uncertainty = (
            self._adapter.predict_next_latent_batch_with_uncertainty(
                latent_t=np.repeat(current_latent.reshape(1, -1), repeats=len(candidates), axis=0),
                action_delta=summary_actions,
                mask_vec=repeated_mask,
            )
        )

        support_penalty = nearest_latent_dist_batch(
            np.asarray(pred_latents, dtype=np.float32), support_latents
        )
        uncertainty_penalty = np.asarray(transition_uncertainty, dtype=np.float32).reshape(-1)
        terminal_latents = np.array(pred_latents, dtype=np.float32, copy=True)

        if rollout_steps > 1:
            latent_step = np.array(pred_latents, dtype=np.float32, copy=True)
            accum_support = support_penalty.astype(np.float32, copy=True)
            accum_uncertainty = uncertainty_penalty.astype(np.float32, copy=True)
            total_weight = 1.0
            step_weight = 1.0
            for _ in range(1, rollout_steps):
                next_latents, next_uncertainty = (
                    self._adapter.predict_next_latent_batch_with_uncertainty(
                        latent_t=latent_step,
                        action_delta=summary_actions,
                        mask_vec=repeated_mask,
                    )
                )
                latent_step = np.array(next_latents, dtype=np.float32, copy=True)
                step_weight *= rollout_discount
                total_weight += step_weight
                accum_support += step_weight * nearest_latent_dist_batch(
                    latent_step, support_latents
                )
                accum_uncertainty += step_weight * np.asarray(
                    next_uncertainty, dtype=np.float32
                ).reshape(-1)
            terminal_latents = latent_step
            support_penalty = (accum_support / max(total_weight, 1e-6)).astype(
                np.float32, copy=False
            )
            uncertainty_penalty = (accum_uncertainty / max(total_weight, 1e-6)).astype(
                np.float32, copy=False
            )

        if goal_latent is None:
            current_goal_l2 = 0.0
            goal_dists = np.zeros(len(candidates), dtype=np.float32)
            progress = np.zeros(len(candidates), dtype=np.float32)
        else:
            current_goal_l2 = float(np.linalg.norm(current_latent - goal_latent))
            goal_dists = np.sqrt(
                np.square(terminal_latents - goal_latent.reshape(1, -1)).sum(axis=1)
            ).astype(np.float32, copy=False)
            progress = (current_goal_l2 - goal_dists).astype(np.float32, copy=False)

        action_penalty = np.asarray(
            [
                action_ood(summary_actions[i], self._summary_mean, self._summary_std)
                for i in range(len(candidates))
            ],
            dtype=np.float32,
        )
        policy_dev = np.asarray(
            [
                float(np.sqrt(np.mean(np.square(chunk - candidates[0][2]))))
                for _, _, chunk in candidates
            ],
            dtype=np.float32,
        )

        norm_progress = normalize_term("progress", progress, term_calibration)
        norm_support = normalize_term("support_penalty", support_penalty, term_calibration)
        norm_action = normalize_term("action_ood", action_penalty, term_calibration)
        norm_dev = normalize_term("policy_deviation", policy_dev, term_calibration)
        norm_unc = normalize_term("transition_uncertainty", uncertainty_penalty, term_calibration)

        scores = (
            goal_weight * norm_progress
            - support_weight * norm_support
            - action_ood_weight * norm_action
            - policy_dev_weight * norm_dev
            - uncertainty_weight * norm_unc
        ).astype(np.float32, copy=False)

        for val in progress.tolist():
            self._term_acc["progress"].append(float(val))
        for val in support_penalty.tolist():
            self._term_acc["support_penalty"].append(float(val))
        for val in action_penalty.tolist():
            self._term_acc["action_ood"].append(float(val))
        for val in policy_dev.tolist():
            self._term_acc["policy_deviation"].append(float(val))
        for val in uncertainty_penalty.tolist():
            self._term_acc["transition_uncertainty"].append(float(val))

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
