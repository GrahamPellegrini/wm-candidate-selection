from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch

from wm_candidate_selection.policy.guard.chunk_metrics import per_sample_chunk_metrics
from wm_candidate_selection.policy.guard.planner import (
    PlannerSearchConfig,
    planner_search_config_from_values,
)
from wm_candidate_selection.policy.shared.common import json_ready
from wm_candidate_selection.policy.shared.data import (
    IndexedPolicyDataConfig,
    future_action_chunk_from_window,
)
from wm_candidate_selection.policy.shared.transforms import se3_regression_metrics
from wm_candidate_selection.world_model.lewm.guard_loop_config import LewmGuardLoopContext


def batched_metrics(
    pred_action: np.ndarray, tgt_tf: torch.Tensor, action_keys: Sequence[str]
) -> dict[str, float]:
    pred_tensor = torch.from_numpy(np.asarray(pred_action, dtype=np.float32)).unsqueeze(0)
    if isinstance(tgt_tf, torch.Tensor):
        tgt_tensor = tgt_tf.unsqueeze(0).cpu().float()
    else:
        tgt_tensor = torch.from_numpy(np.asarray(tgt_tf, dtype=np.float32)).unsqueeze(0).float()
    return se3_regression_metrics(pred_tensor, tgt_tensor, action_keys=tuple(action_keys))


def world_model_planner_config(config: Any) -> PlannerSearchConfig:
    parameterization = str(config.planner_parameterization)
    if parameterization == "support_mix":
        parameterization = "raw_chunk"
    return planner_search_config_from_values(
        parameterization=parameterization,
        num_samples=int(config.planner_num_samples),
        iterations=int(config.planner_iterations),
        elite_fraction=float(config.planner_elite_fraction),
        return_topk=int(config.planner_return_topk),
        noise_scale=float(config.planner_noise_scale),
        min_std_scale=float(config.planner_min_std_scale),
        std_decay=float(config.planner_std_decay),
        basis_rank=int(config.planner_basis_rank),
        seed=int(config.planner_seed),
    )


def jsonable_planner_stats(stats: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in stats.items():
        if isinstance(value, (int, float, np.integer, np.floating)):
            out[str(key)] = float(value)
        elif isinstance(value, str):
            out[str(key)] = value
        else:
            out[str(key)] = json_ready(value)
    return out


def candidate_chunks_from_baseline_decision(
    *,
    baseline_payload: Mapping[str, Any],
    windows_by_id: Mapping[str, Any],
    cfg: IndexedPolicyDataConfig,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    act_chunk = np.asarray(baseline_payload.get("act_action_chunk", ()), dtype=np.float32)
    if act_chunk.size:
        rows.append({"source": "act", "reference_window_id": None, "chunk": act_chunk})
        seen_sources.add("act")
    for candidate in baseline_payload.get("candidate_decompositions", ()):
        source = str(candidate.get("source", "")).strip()
        if not source or source in seen_sources or source == "act":
            continue
        reference_window_id = candidate.get("reference_window_id")
        if not reference_window_id:
            continue
        reference_window = windows_by_id.get(str(reference_window_id))
        if reference_window is None:
            continue
        chunk, _ = future_action_chunk_from_window(reference_window, cfg)
        rows.append(
            {
                "source": source,
                "reference_window_id": str(reference_window_id),
                "chunk": np.asarray(chunk, dtype=np.float32),
            }
        )
        seen_sources.add(source)
    return rows


def select_best_candidate(
    *,
    candidate_rows: list[dict[str, Any]],
    context: LewmGuardLoopContext,
) -> tuple[dict[str, Any], float, str]:
    if not candidate_rows:
        raise ValueError("Cannot select best candidate from empty list")

    best_row = candidate_rows[0]
    best_cost = float("inf")
    best_source = "act"

    for row in candidate_rows:
        source = row.get("source", "")
        chunk = row.get("chunk")
        if chunk is None:
            continue

        metrics = per_sample_chunk_metrics(
            predicted=torch.from_numpy(chunk.astype(np.float32)).unsqueeze(0),
            action_keys=tuple(context.action_keys),
        )
        cost = float(metrics.get("translation_l2", float("inf")))

        if cost < best_cost:
            best_cost = cost
            best_row = row
            best_source = source

    return best_row, best_cost, best_source
