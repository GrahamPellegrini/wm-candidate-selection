"""V-JEPA2 no-AC: neutral action inputs for every candidate."""

from __future__ import annotations

from typing import Any

import numpy as np

from wm_candidate_selection.world_model.scorer_base import (
    GOAL_CONDITIONAL_ACCESS,
    nearest_latent_dist_batch,
    normalize_term,
)
from wm_candidate_selection.world_model.vjepa2_ac.act_adapter import ActWorldModelAdapter


class Vjepa2NoAcScorer:
    """Score candidates using the same action head with zero action inputs."""

    def __init__(
        self,
        *,
        adapter: ActWorldModelAdapter,
    ) -> None:
        self._adapter = adapter
        self._term_acc: dict[str, list[float]] = {
            "progress": [],
            "support_penalty": [],
            "transition_uncertainty": [],
        }

    def get_term_accumulator(self) -> dict[str, list[float]]:
        return self._term_acc

    def information_access(self):
        return GOAL_CONDITIONAL_ACCESS

    def wm_family(self) -> str:
        return "vjepa2_no_ac"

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
        """Score candidates by forward prediction without conditioning on actions.

        All candidates predict the same next latent (expected next frame),
        so they all receive equal scores. This means that without
        action conditioning, the world model cannot discriminate between
        candidate actions.
        """
        rollout_steps = max(1, int(getattr(config, "rollout_steps", 1)))
        rollout_discount = float(getattr(config, "rollout_discount", 0.75))
        support_weight = float(getattr(config, "support_weight", 0.25))
        uncertainty_weight = float(getattr(config, "uncertainty_weight", 0.0))
        term_calibration = getattr(config, "term_calibration", None)

        num_candidates = len(candidates)

        # Predict next latent without conditioning on actions.
        # Use the adapter contract width, but pass neutral actions for all candidates.
        action_dim = int(getattr(self._adapter, "config").action_dim)
        zero_actions = np.zeros((num_candidates, action_dim), dtype=np.float32)
        mask_dim = int(getattr(self._adapter, "config").mask_dim)
        raw_mask = np.asarray(current_mask, dtype=np.float32).reshape(-1)
        canonical_mask = np.zeros(mask_dim, dtype=np.float32)
        canonical_mask[: min(len(raw_mask), mask_dim)] = raw_mask[: min(len(raw_mask), mask_dim)]
        repeated_mask = np.repeat(canonical_mask.reshape(1, -1), repeats=num_candidates, axis=0)

        pred_latents, transition_uncertainty = (
            self._adapter.predict_next_latent_batch_with_uncertainty(
                latent_t=np.repeat(current_latent.reshape(1, -1), repeats=num_candidates, axis=0),
                action_delta=zero_actions,  # All zeros: action-blind prediction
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
            accum_support = np.array(support_penalty, dtype=np.float32, copy=True)
            accum_uncertainty = np.array(uncertainty_penalty, dtype=np.float32, copy=True)
            total_weight = 1.0
            step_weight = 1.0
            for _ in range(1, rollout_steps):
                next_latents, next_uncertainty = (
                    self._adapter.predict_next_latent_batch_with_uncertainty(
                        latent_t=latent_step,
                        action_delta=zero_actions,  # Still action-blind
                        mask_vec=repeated_mask,
                    )
                )
                latent_step = np.array(next_latents, dtype=np.float32, copy=True)
                step_weight *= rollout_discount
                total_weight += step_weight

                accum_support += step_weight * nearest_latent_dist_batch(
                    latent_step, support_latents
                )
                accum_uncertainty += (
                    np.asarray(next_uncertainty, dtype=np.float32).reshape(-1) * step_weight
                )
                terminal_latents = np.array(latent_step, dtype=np.float32, copy=True)

            support_penalty = accum_support / max(total_weight, 1e-6)
            uncertainty_penalty = accum_uncertainty / max(total_weight, 1e-6)

        progress_term = np.zeros(num_candidates, dtype=np.float32)
        if goal_latent is not None:
            goal_dists = np.asarray(
                [
                    np.sqrt(np.square(terminal_latents[i] - goal_latent).sum())
                    for i in range(num_candidates)
                ],
                dtype=np.float32,
            )
            current_goal_dist = float(np.sqrt(np.square(current_latent - goal_latent).sum()))
            progress_term = np.maximum(0.0, current_goal_dist - goal_dists).astype(np.float32)

        progress_term = normalize_term("progress", progress_term, term_calibration)
        support_penalty = normalize_term("support_penalty", support_penalty, term_calibration)
        uncertainty_penalty = normalize_term(
            "transition_uncertainty", uncertainty_penalty, term_calibration
        )

        self._term_acc["progress"].extend(progress_term.tolist())
        self._term_acc["support_penalty"].extend(support_penalty.tolist())
        self._term_acc["transition_uncertainty"].extend(uncertainty_penalty.tolist())

        scores = (
            progress_term
            - support_weight * support_penalty
            - uncertainty_weight * uncertainty_penalty
        ).astype(np.float32)

        return {"scores": scores}
