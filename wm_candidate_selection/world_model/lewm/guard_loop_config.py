from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from wm_candidate_selection.evaluation.run_io import RunArtifacts as _GuardRunArtifacts
from wm_candidate_selection.policy.guard.planner import PlannerSearchConfig
from wm_candidate_selection.policy.shared.data import IndexedPolicyDataConfig

if TYPE_CHECKING:
    from wm_candidate_selection.world_model.lewm.guard import LewmGuardConfig


@dataclass
class LewmGuardAccumulators:
    act_costs: list[float] = field(default_factory=list)
    selected_costs: list[float] = field(default_factory=list)
    best_costs: list[float] = field(default_factory=list)
    wins: int = 0
    lewm_margin_over_baseline: list[float] = field(default_factory=list)
    choice_non_act: int = 0
    choice_matches_baseline: int = 0
    choice_beats_act: int = 0
    chosen_override_count: int = 0
    lewm_candidate_count_rows: list[int] = field(default_factory=list)
    lewm_selected_counts: dict[str, int] = field(default_factory=dict)
    lewm_metric_rows: list[dict[str, float]] = field(default_factory=list)
    act_metric_rows: list[dict[str, float]] = field(default_factory=list)
    baseline_metric_rows: list[dict[str, float]] = field(default_factory=list)
    emitted_candidate_rows: list[dict[str, Any]] = field(default_factory=list)
    lewm_choice_rows: list[dict[str, Any]] = field(default_factory=list)
    lewm_cost_rows: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_resumed(cls, resumed: Mapping[str, Any]) -> "LewmGuardAccumulators":
        return cls(
            act_costs=list(resumed["act_costs"]),
            selected_costs=list(resumed["selected_costs"]),
            best_costs=list(resumed["best_costs"]),
            wins=int(resumed["wins"]),
            lewm_margin_over_baseline=list(resumed["lewm_margin_over_baseline"]),
            choice_non_act=int(resumed["choice_non_act"]),
            choice_matches_baseline=int(resumed["choice_matches_baseline"]),
            choice_beats_act=int(resumed["choice_beats_act"]),
            chosen_override_count=int(resumed["chosen_override_count"]),
            lewm_candidate_count_rows=list(resumed["lewm_candidate_count_rows"]),
            lewm_selected_counts=dict(resumed["lewm_selected_counts"]),
            lewm_metric_rows=list(resumed["lewm_metric_rows"]),
            act_metric_rows=list(resumed["act_metric_rows"]),
            baseline_metric_rows=list(resumed["baseline_metric_rows"]),
            emitted_candidate_rows=list(resumed["emitted_candidate_rows"]),
            lewm_choice_rows=list(resumed["lewm_choice_rows"]),
            lewm_cost_rows=list(resumed["lewm_cost_rows"]),
        )


@dataclass(frozen=True)
class LewmGuardLoopContext:
    config: LewmGuardConfig
    baseline: _GuardRunArtifacts
    lewm_runtime: Any
    window_lookup: Mapping[str, Any]
    policy_cfg: IndexedPolicyDataConfig
    action_keys: Sequence[str]
    obs_len: int
    pred_len: int
    planner_enabled: bool
    world_model_only: bool
    candidate_world_model: bool
    planner_config: PlannerSearchConfig | None


@dataclass
class WindowSelectionResult:
    candidate_rows: list[dict[str, Any]]
    candidate_costs: np.ndarray
    planner_stats: dict[str, float]
    best_row: dict[str, Any]
    best_source: str
    best_cost: float
    reference_source: str
    reference_reference_window_id: Any
    reference_cost: float
    reference_chunk: np.ndarray
    margin_over_baseline: float
    use_lewm_override: bool
    chosen_source: str
    chosen_cost: float
