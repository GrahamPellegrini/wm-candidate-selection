"""Training-only action prior, without learned weights or a rollout model.

Use a fixed per-dimension z-score of step deltas against training-only mean/std.
The bound penalty is computed for logging but excluded from selection.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


def policy_state_chunks_to_action_deltas(
    candidate_chunks: Sequence[np.ndarray],
    *,
    current_state: np.ndarray,
) -> np.ndarray:
    """Convert absolute policy-state targets to training-prior per-step deltas."""
    chunks = np.stack(
        [np.asarray(chunk, dtype=np.float32) for chunk in candidate_chunks],
        axis=0,
    )
    state = np.asarray(current_state, dtype=np.float32).reshape(-1)
    if chunks.ndim != 3 or chunks.shape[-1] != state.shape[0]:
        raise ValueError(
            f"Candidate/state shape mismatch: candidates={chunks.shape}, state={state.shape}"
        )
    deltas = np.empty_like(chunks, dtype=np.float32)
    deltas[:, 0, :] = chunks[:, 0, :] - state.reshape(1, -1)
    if chunks.shape[1] > 1:
        deltas[:, 1:, :] = chunks[:, 1:, :] - chunks[:, :-1, :]
    if not np.all(np.isfinite(deltas)):
        raise ValueError("Converted training-prior action deltas contain non-finite values")
    return deltas


def _load_action_stats(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(Path(path)) as payload:
        mean = np.asarray(payload["mean"], dtype=np.float32).reshape(-1)
        std = np.asarray(payload["std"], dtype=np.float32).reshape(-1)
        minimum = np.asarray(payload["minimum"], dtype=np.float32).reshape(-1)
        maximum = np.asarray(payload["maximum"], dtype=np.float32).reshape(-1)
    if np.any(std <= 0.0):
        raise ValueError(f"Action stats std contains non-positive entries: {path}")
    return mean, std, minimum, maximum


def _action_prior(
    candidate_chunks: list[np.ndarray],
    *,
    current_state: np.ndarray,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    action_min: np.ndarray,
    action_max: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    deltas = policy_state_chunks_to_action_deltas(
        candidate_chunks,
        current_state=np.asarray(current_state, dtype=np.float32),
    )
    z = (deltas - action_mean.reshape(1, 1, -1)) / action_std.reshape(1, 1, -1)
    action_penalty = np.mean(z**2, axis=(1, 2)).astype(np.float32, copy=False)
    upper = np.maximum(deltas - action_max.reshape(1, 1, -1), 0.0)
    lower = np.maximum(action_min.reshape(1, 1, -1) - deltas, 0.0)
    overshoot = (upper + lower) / action_std.reshape(1, 1, -1)
    bound_penalty = np.mean(overshoot**2, axis=(1, 2)).astype(np.float32, copy=False)
    return action_penalty, bound_penalty
