"""Abstract predictor interface for world models.

All world-model scorers delegate candidate scoring to a predictor that encapsulates
the forward-pass logic. This base class defines the interface, allowing scorers to be
agnostic to the underlying predictor architecture.

Predictors may be:
  - Latent-space predictors map current embedding and action to a predicted embedding.
  - Trajectory-space predictors (LeWM) - use full episode context to evaluate action cost
  - Hybrid or fallback predictors - combine multiple strategies

Subclasses implement `score_candidates(...)` which takes context-specific kwargs and returns
candidate scores. Context setup (window metadata, episode lookup, etc.) is the responsibility
of the scorer, not the predictor.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from wm_candidate_selection.world_model.scorer_base import nearest_latent_dist


class PredictorBase(ABC):
    """Abstract predictor interface.

    Subclasses implement candidate scoring in their specific embedding/cost space.
    """

    @abstractmethod
    def family(self) -> str:
        """Return the predictor family name (e.g., 'vjepa2_ac', 'lewm', 'dexwm')."""

    @abstractmethod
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
        """Score action candidates.

        Parameters
        ----------
        current_latent : (D,)
            Current state embedding in the predictor's latent space.
        candidates : list[(name, source, chunk)]
            Action candidates: (id_string, source_label, (T, action_dim) array)
        support_latents : (M, D)
            Reference embeddings for in-support penalty.
        current_state : (state_dim,)
            Current robot state (joint positions, etc.).
        current_mask : (mask_dim,)
            Binary or soft masking over state dimensions.
        goal_latent : (D,) or None
            Optional goal embedding for progress-based scoring.
        config : Any
            Scorer configuration object (supports getattr for hyperparameters).

        Returns
        -------
        dict[str, np.ndarray]
            Scoring breakdown. Must include 'scores' key with shape (B,).
            May include auxiliary outputs for analysis.
        """


class FallbackPredictorUnavailable(PredictorBase):
    """Fallback when no predictor is available - returns zero scores.

    Used when DexWM CDiT weights are unavailable and no alternative predictor
    is configured. Allows the pipeline to continue with policy-only selection.
    """

    def family(self) -> str:
        return "fallback_unavailable"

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
        return {
            "scores": np.zeros(len(candidates), dtype=np.float32),
        }


class LatentSpaceFallbackPredictor(PredictorBase):
    """Fallback predictor using latent-space distance scoring.

    When a model-based predictor (CDiT, LeWM) is unavailable, fall back to
    simple latent-space metrics: distance to support set and goal progress.
    This allows DexWM to continue operating using extracted DINOv2 embeddings.
    """

    def family(self) -> str:
        return "latent_space_fallback"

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
        # Without a forward model, candidates are indistinguishable in latent space.
        # Return: zero progress + support penalty (distance to distribution).
        B = len(candidates)

        support_penalty = np.asarray(
            [nearest_latent_dist(current_latent, support_latents) for _ in range(B)],
            dtype=np.float32,
        )
        support_weight = float(getattr(config, "support_weight", 0.25))
        scores = (-support_weight * support_penalty).astype(np.float32)

        return {
            "scores": scores,
            "support_penalty": support_penalty,
            "note": "using latent-space fallback (model unavailable)",
        }
