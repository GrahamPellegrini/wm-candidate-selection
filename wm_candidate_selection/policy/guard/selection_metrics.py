"""Baseline-selection rates for frozen ACT and diffusion candidate pools."""
from __future__ import annotations

from typing import Mapping

_BASELINE_INDEX = 0
_INDEXED_SOURCE_PREFIXES = ("diffusion_transformer_", "diffusion_", "act_prior_")

def candidate_index_from_source(source: str) -> int | None:
    """Map a decision's ``selected_source`` label back to its pool index.

    ``"act"`` is index 0 by convention in ACT pools; frozen pools use an explicit
    numeric suffix. Returns None for labels outside the frozen-pool vocabulary
    (retrieval references, for instance).
    """
    label = str(source)
    if label == "act":
        return _BASELINE_INDEX
    for prefix in _INDEXED_SOURCE_PREFIXES:
        if label.startswith(prefix):
            suffix = label[len(prefix) :]
            if suffix.isdigit():
                return int(suffix)
    return None


def baseline_selected_count(selected_counts: Mapping[str, int]) -> int:
    """How many selections kept candidate 0, given counts keyed by source label."""
    return sum(
        int(count)
        for source, count in selected_counts.items()
        if candidate_index_from_source(source) == _BASELINE_INDEX
    )


def baseline_selection_rates(
    selected_counts: Mapping[str, int], *, num_windows: int
) -> dict[str, float]:
    """The ``act_selected_rate`` / ``non_act_selected_rate`` pair for a metrics summary."""
    rate = float(baseline_selected_count(selected_counts) / max(1, int(num_windows)))
    return {"act_selected_rate": rate, "non_act_selected_rate": float(1.0 - rate)}

