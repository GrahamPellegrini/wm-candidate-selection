from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class WindowContext:
    """Everything needed to score and record one prediction window.

    Callers build this per window from their own DataLoader / window-ID
    iteration and pass the stream to run_guard().
    """

    window_id: str
    meta: dict[str, Any]
    candidates: list[tuple[str, str | None, np.ndarray]]
    tgt_tf: np.ndarray | None
    policy_inference_ms: float = 0.0
    # Window temporal coordinates. needed by LeWM and any scorer that accesses raw data
    t0: int = 0
    obs_len: int = 16
    pred_len: int = 16
    # Optional WM inputs. can be omitted for policy-only (B1) runs
    current_latent: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float32))
    support_latents: np.ndarray = field(default_factory=lambda: np.zeros((0, 1), dtype=np.float32))
    current_state: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float32))
    current_mask: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float32))
    goal_latent: np.ndarray | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GuardRunConfig:
    selection_mode: str = "best_score"
    # Global candidate indices eligible for selection.  The scorer may still
    # score the full frozen pool so candidate 0 remains available as the
    # policy baseline, while B3 can restrict authority to indices 1..K-1.
    eligible_candidate_indices: tuple[int, ...] | None = None
    override_margin: float = 0.0
    max_policy_deviation: float = 0.35
    uncertainty_threshold: float | None = None
    goal_weight: float = 1.0
    support_weight: float = 0.25
    action_ood_weight: float = 0.1
    policy_deviation_weight: float = 0.05
    uncertainty_weight: float = 0.0
    rollout_steps: int = 1
    rollout_discount: float = 0.75
    term_calibration: dict[str, dict[str, float]] | None = None
    progress_every: int = 100
    policy_family: str = "act"
    wm_family: str = "none"
    pipeline_name: str = "EgoDex benchmark Generic Guard"
    schema_version: str = "wm_candidate_selection.guard_runner.v1"


@dataclass
class GuardRunResult:
    output_dir: Path
    metrics_summary: dict[str, Any]
    num_windows: int
    timing_path: Path
    decision_path: Path
