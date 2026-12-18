"""Historical pooled-latent DexWM diagnostic scorer.

This path retains the source placeholder that gives each candidate the same
predicted latent. Native model scoring remains in DexWMNativeScorer.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from wm_candidate_selection.world_model.dexwm.model import DexWMWrapper, _CDiTStub
from wm_candidate_selection.world_model.predictor_base import (
    LatentSpaceFallbackPredictor,
    PredictorBase,
)
from wm_candidate_selection.world_model.scorer_base import nearest_latent_dist as _nearest_l2


class DexWMPooledScorer:
    """WorldModelScorer wrapping DexWMWrapper with optional fallback.

    Parameters
    ----------
    model : DexWMWrapper or None
        Loaded DexWM model (call .load() before passing here), or None to use fallback.
    device : str
        Torch device string.
    pred_len : int
        Action chunk prediction horizon (must match model config).
    fallback_predictor : PredictorBase or None
        Fallback predictor (e.g., LeWmPredictor) if CDiT is unavailable.
        If both model and fallback are None, raises ValueError.
    """

    def __init__(
        self,
        model: DexWMWrapper | None = None,
        *,
        device: str = "cuda",
        pred_len: int = 16,
        fallback_predictor: PredictorBase | None = None,
        allow_fallback: bool = False,
    ) -> None:
        self._model = model
        self._device = torch.device(device if torch.cuda.is_available() else "cpu")
        self._pred_len = pred_len
        self._fallback_reason = None

        # Determine if we're using fallback (CDiT stub or external fallback).
        # Main benchmark runs must not silently fall back, otherwise the reported
        # DexWM branch is not actually DexWM.
        cdit_available = (
            model is not None and model._loaded and not isinstance(model._cdit, _CDiTStub)
        )
        if not cdit_available:
            if model is None:
                self._fallback_reason = "DexWM model not loaded"
            elif not model._loaded:
                self._fallback_reason = "DexWM model not initialized"
            else:
                self._fallback_reason = "DexWM CDiT unavailable (using stub)"
            if not allow_fallback:
                raise RuntimeError(
                    f"DexWM scorer is not valid for benchmark use: {self._fallback_reason}. "
                    "Provide a loadable CDiT implementation/checkpoint, or pass "
                    "--allow-dexwm-fallback only for explicitly labeled diagnostics."
                )
            self._fallback = fallback_predictor or LatentSpaceFallbackPredictor()
            self._using_fallback = True
        else:
            self._fallback = fallback_predictor
            self._using_fallback = False

    def wm_family(self) -> str:
        family = "dexwm"
        if self._using_fallback:
            if self._fallback:
                family += f"_fallback_{self._fallback.family()}"
            if self._fallback_reason:
                family += f"__{self._fallback_reason.replace(' ', '_')}"
        return family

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
        # Fallback to alternative predictor if CDiT is unavailable
        if self._using_fallback and self._fallback:
            return self._fallback.score_candidates(
                current_latent=current_latent,
                candidates=candidates,
                support_latents=support_latents,
                current_state=current_state,
                current_mask=current_mask,
                goal_latent=goal_latent,
                config=config,
            )

        goal_weight = float(getattr(config, "goal_weight", 1.0))
        support_weight = float(getattr(config, "support_weight", 0.25))

        D = current_latent.shape[0]
        B = len(candidates)

        # Stack candidate action chunks → (B, pred_len, action_dim)
        _action_chunks = np.stack([chunk for _, _, chunk in candidates], axis=0).astype(np.float32)

        # CDiT requires full patch-level embeddings (B, T, P, D), but the guard
        # provides mean-pooled latents (D,). Fall back to support-distance scoring
        # until patch-level test embeddings are extracted.
        # TODO: extract patch-level test embeddings and call model.predict() with
        #       full (B, T, P, D) patch tokens via UpstreamDexWMRuntime.
        goal_pred_mean = np.tile(current_latent.reshape(1, D), (B, 1))

        # Support penalty: nearest neighbour L2 in latent space
        support_penalty = np.asarray(
            [_nearest_l2(goal_pred_mean[i], support_latents) for i in range(B)],
            dtype=np.float32,
        )

        # Goal progress
        if goal_latent is not None:
            current_goal_l2 = float(np.linalg.norm(current_latent - goal_latent))
            goal_dists = np.sqrt(
                np.square(goal_pred_mean - goal_latent.reshape(1, D)).sum(axis=1)
            ).astype(np.float32)
            progress = (current_goal_l2 - goal_dists).astype(np.float32)
        else:
            current_goal_l2 = 0.0
            goal_dists = np.zeros(B, dtype=np.float32)
            progress = np.zeros(B, dtype=np.float32)

        scores = (goal_weight * progress - support_weight * support_penalty).astype(np.float32)

        return {
            "scores": scores,
            "current_goal_l2": np.asarray([current_goal_l2], dtype=np.float32),
            "goal_dists": goal_dists,
            "progress": progress,
            "support_penalty": support_penalty,
            "goal_pred_mean": goal_pred_mean,
        }
