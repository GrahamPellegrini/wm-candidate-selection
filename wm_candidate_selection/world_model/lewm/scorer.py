from __future__ import annotations

from typing import Any

import numpy as np

from wm_candidate_selection.world_model.lewm.runtime import (
    score_export_window_candidates,
    score_history_only_candidates,
)
from wm_candidate_selection.world_model.scorer_base import CAUSAL_ACCESS, ORACLE_TERMINAL_ACCESS


class LewmRolloutScorer:
    """Historical LeWM rollout costs conditioned on the true terminal image."""

    def __init__(self, lewm_runtime: Any) -> None:
        self._runtime = lewm_runtime
        self._task: str = ""
        self._episode_id: str = ""
        self._t0: int = 0
        self._obs_len: int = 16
        self._pred_len: int = 16

    def set_window_context(
        self, *, task: str, episode_id: str, t0: int, obs_len: int, pred_len: int
    ) -> None:
        self._task = task
        self._episode_id = episode_id
        self._t0 = t0
        self._obs_len = obs_len
        self._pred_len = pred_len

    def prepare_window(self, ctx: Any) -> None:
        """Called by guard_runner before score_candidates; populates context from WindowContext."""
        self.set_window_context(
            task=str(ctx.meta.get("task", "")),
            episode_id=str(ctx.meta.get("episode_id", "")),
            t0=int(ctx.t0),
            obs_len=int(ctx.obs_len),
            pred_len=int(ctx.pred_len),
        )

    def information_access(self):
        return ORACLE_TERMINAL_ACCESS

    def wm_family(self) -> str:
        return "lewm"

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
        del current_latent, support_latents, current_state, current_mask, goal_latent, config
        chunks = [np.asarray(chunk, dtype=np.float32) for _, _, chunk in candidates]
        costs = score_export_window_candidates(
            self._runtime,
            task=self._task,
            episode_id=self._episode_id,
            t0=self._t0,
            obs_len=self._obs_len,
            pred_len=self._pred_len,
            candidate_chunks=chunks,
        )
        costs_arr = np.asarray(costs, dtype=np.float32)
        return {
            "scores": -costs_arr,
            "lewm_costs": costs_arr,
        }


class CausalLewmRolloutScorer(LewmRolloutScorer):
    """Goal-free LeWM rollout scored against a training-only latent bank."""

    def __init__(self, lewm_runtime: Any, support_latents: np.ndarray) -> None:
        super().__init__(lewm_runtime)
        self._support_latents = np.asarray(support_latents, dtype=np.float32)

    def information_access(self):
        return CAUSAL_ACCESS

    def wm_family(self) -> str:
        return "lewm_causal_support"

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
        del current_latent, support_latents, current_state, current_mask
        if goal_latent is not None:
            raise ValueError("Causal LeWM scorer forbids goal_latent")
        chunks = [np.asarray(chunk, dtype=np.float32) for _, _, chunk in candidates]
        return score_history_only_candidates(
            self._runtime,
            task=self._task,
            episode_id=self._episode_id,
            t0=self._t0,
            obs_len=self._obs_len,
            pred_len=self._pred_len,
            candidate_chunks=chunks,
            support_latents=self._support_latents,
            support_weight=float(getattr(config, "support_weight", 0.25)),
            action_ood_weight=float(getattr(config, "action_ood_weight", 0.1)),
            policy_deviation_weight=float(getattr(config, "policy_deviation_weight", 0.05)),
        )
