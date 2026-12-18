from __future__ import annotations

from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np
import torch
from torch import Tensor


@runtime_checkable
class PolicyRuntime(Protocol):
    """Minimal interface any policy must satisfy to plug into the generic guard runner."""

    def predict_action_chunk(
        self,
        batch: Mapping[str, Any],
        *,
        stats: Mapping[str, Tensor],
        device: torch.device,
    ) -> Tensor: ...

    def normalize_batch(
        self,
        batch: Mapping[str, Any],
        *,
        stats: Mapping[str, Tensor],
        device: torch.device,
        include_action: bool,
    ) -> dict[str, Tensor]: ...

    def denormalize_action(
        self,
        action: Tensor,
        stats: Mapping[str, Tensor],
    ) -> Tensor: ...

    def policy_family(self) -> str:
        """Return a short string identifier, e.g. 'act' or 'diffusion_transformer'."""
        ...


@runtime_checkable
class WorldModelScorer(Protocol):
    """Minimal interface any world model must satisfy to plug into the generic guard runner."""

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
        """Score a pool of candidate action chunks.

        Returns a dict with at minimum the key ``"scores"`` (shape ``(N,)``
        float32, higher is better) plus optional per-term arrays for logging.
        """
        ...

    def wm_family(self) -> str:
        """Return a short string identifier, e.g. 'vjepa2_ac', 'lewm', 'dexwm'."""
        ...

    def information_access(self) -> Any:
        """Return the scorer's ``InformationAccess`` declaration.

        Required: the fair-evaluation contract records whether selection saw the
        prediction horizon, and it cannot infer that from the runner alone.
        """
        ...
