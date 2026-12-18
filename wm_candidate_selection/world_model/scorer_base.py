from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class InformationAccess:
    """What a scorer is allowed to look at when it ranks candidates.

    Declared by the scorer, because only the scorer knows. The runners used to
    hardcode ``goal_source="none"`` and derive the future-frame flag from the
    extraction manifest, which is silent about scorers that read the episode
    directly: the goal-conditioned LeWM scorer reads the terminal frame of the
    *prediction* horizon straight out of the LeWM export, so no extraction
    manifest could ever reveal it and the run claimed to be causal.
    """

    goal_source: str = "none"
    uses_future_frames: bool = False
    uses_target_actions: bool = False
    #: True when the scorer adds a goal term *if* the runner supplies a goal latent.
    #: Such a scorer is causal only while no goal is supplied, so the declaration alone
    #: does not settle causality, see :func:`effective_information_access`.
    goal_conditional: bool = False

    @property
    def is_causal(self) -> bool:
        return not (self.uses_future_frames or self.uses_target_actions)


#: Observation-only scoring, unconditionally: no goal term exists.
CAUSAL_ACCESS = InformationAccess()
#: Causal until the runner supplies a goal latent, which is the oracle terminal frame.
GOAL_CONDITIONAL_ACCESS = InformationAccess(goal_conditional=True)
#: Conditioned on the true terminal frame of the prediction horizon, always.
ORACLE_TERMINAL_ACCESS = InformationAccess(goal_source="oracle_terminal", uses_future_frames=True)


def effective_information_access(
    access: InformationAccess, *, goal_supplied: bool
) -> InformationAccess:
    """Resolve a declaration against what the runner actually supplied.

    Most scorers carry an optional goal term that is inert while ``goal_latent`` is
    None and oracle-conditioned the moment it is not. Recording the static
    declaration would call such a run causal even when a goal was passed.
    """
    if not goal_supplied:
        return replace(access, goal_conditional=False)
    return replace(
        access,
        goal_source="oracle_terminal",
        uses_future_frames=True,
        goal_conditional=False,
    )


def scorer_information_access(scorer: Any) -> InformationAccess:
    """Read a scorer's declared information access.

    Raises rather than assuming causal. A scorer that forgets to declare is
    exactly the case that produced a false causality claim, so silence must not
    resolve to the favourable answer.
    """
    declared = getattr(scorer, "information_access", None)
    if declared is None:
        raise TypeError(
            f"{type(scorer).__name__} does not declare information_access(). Every scorer "
            "must state whether it reads the prediction horizon; the fair-evaluation "
            "contract records it and cannot infer it."
        )
    access = declared() if callable(declared) else declared
    if not isinstance(access, InformationAccess):
        raise TypeError(
            f"{type(scorer).__name__}.information_access() returned {type(access).__name__}, "
            "expected InformationAccess"
        )
    return access


def nearest_latent_dist(latent: np.ndarray, support: np.ndarray) -> float:
    if support.shape[0] == 0:
        return 0.0
    diffs = support - latent.reshape(1, -1)
    return float(np.sqrt(np.square(diffs).sum(axis=1)).min())


def nearest_latent_dist_batch(latents: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Compute nearest support distance for a batch of latents.

    latents: (N, D), support: (M, D) → returns (N,) float32.
    Uses the L2 identity ||x-y||^2 = ||x||^2 - 2*x@y^T + ||y||^2 to leverage
    BLAS matrix multiply rather than allocating N separate (M, D) difference arrays.
    """
    N = latents.shape[0]
    if support.shape[0] == 0:
        return np.zeros(N, dtype=np.float32)
    q = latents.astype(np.float32, copy=False)  # (N, D)
    s = support.astype(np.float32, copy=False)  # (M, D)
    s_sq = (s * s).sum(axis=1).astype(np.float32)  # (M,)
    q_sq = np.einsum("nd,nd->n", q, q)  # (N,)
    cross = q @ s.T  # (N, M) , BLAS SGEMM
    dist_sq = np.maximum(q_sq[:, None] - 2.0 * cross + s_sq[None, :], 0.0)  # (N, M)
    return np.sqrt(dist_sq.min(axis=1)).astype(np.float32, copy=False)  # (N,)


def action_ood(action: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    eps = 1e-6
    z = np.abs((action - mean) / np.maximum(std, eps))
    return float(z.mean())


def normalize_term(
    name: str,
    values: np.ndarray,
    calibration: Mapping[str, Mapping[str, float]] | None,
) -> np.ndarray:
    vec = np.asarray(values, dtype=np.float32)
    if not calibration or name not in calibration:
        return vec
    cfg = calibration.get(name, {})
    mean = float(cfg.get("mean", 0.0))
    std = float(cfg.get("std", 1.0))
    if (not np.isfinite(std)) or std <= 1e-4:
        return vec
    return ((vec - mean) / std).astype(np.float32, copy=False)
