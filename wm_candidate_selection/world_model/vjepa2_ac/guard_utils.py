"""Historical lookahead score, including its RMS action penalty.

This differs from the generic action-head scorer's mean absolute penalty.
Keep both calculations for exact scientific parity with the source.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from wm_candidate_selection.policy.shared.data import (
    IndexedPolicyDataConfig,
    future_action_chunk_from_window,
)
from wm_candidate_selection.world_model.scorer_base import nearest_latent_dist, normalize_term
from wm_candidate_selection.world_model.vjepa2_ac.action_repr import (
    ActionConditioningSpec,
    policy_state_from_window,
    summarize_policy_chunk,
)
from wm_candidate_selection.world_model.vjepa2_ac.guard_config import PolicyGuardConfig, _BankEntry


def action_ood(summary_action, mean, std):
    z = (summary_action - mean) / np.maximum(std, 1e-6)
    return float(np.sqrt(np.mean(np.square(z))))


def score_candidate_pool(
    *,
    current_latent: np.ndarray,
    current_state: np.ndarray,
    current_mask: np.ndarray,
    goal_latent: np.ndarray | None,
    candidates: Sequence[tuple[str, str | None, np.ndarray]],
    support_latents: np.ndarray,
    summary_mean: np.ndarray,
    summary_std: np.ndarray,
    adapter: Any,
    action_spec: ActionConditioningSpec,
    resolved: Any,
) -> dict[str, np.ndarray]:
    summary_actions = np.stack(
        [
            summarize_policy_chunk(
                current_state=current_state, action_chunk=candidate_chunk, spec=action_spec
            )
            for _, _, candidate_chunk in candidates
        ],
        axis=0,
    ).astype(np.float32, copy=False)
    pred_latents, transition_uncertainty = adapter.predict_next_latent_batch_with_uncertainty(
        latent_t=np.repeat(current_latent.reshape(1, -1), repeats=len(candidates), axis=0),
        action_delta=summary_actions,
        mask_vec=np.repeat(current_mask.reshape(1, -1), repeats=len(candidates), axis=0),
    )
    rollout_steps = max(1, int(resolved.rollout_steps))
    rollout_discount = float(resolved.rollout_discount)
    support_penalty = np.asarray(
        [nearest_latent_dist(pred_latents[idx], support_latents) for idx in range(len(candidates))],
        dtype=np.float32,
    )
    uncertainty_penalty = np.asarray(transition_uncertainty, dtype=np.float32).reshape(-1)
    terminal_latents = np.array(pred_latents, dtype=np.float32, copy=True)
    if rollout_steps > 1:
        latent_step = np.array(pred_latents, dtype=np.float32, copy=True)
        repeated_mask = np.repeat(current_mask.reshape(1, -1), repeats=len(candidates), axis=0)
        accum_support = support_penalty.astype(np.float32, copy=True)
        accum_uncertainty = uncertainty_penalty.astype(np.float32, copy=True)
        total_weight = 1.0
        step_weight = 1.0
        for _ in range(1, rollout_steps):
            next_latents, next_uncertainty = adapter.predict_next_latent_batch_with_uncertainty(
                latent_t=latent_step,
                action_delta=summary_actions,
                mask_vec=repeated_mask,
            )
            latent_step = np.array(next_latents, dtype=np.float32, copy=True)
            step_weight *= rollout_discount
            total_weight += step_weight
            accum_support += step_weight * np.asarray(
                [
                    nearest_latent_dist(latent_step[idx], support_latents)
                    for idx in range(len(candidates))
                ],
                dtype=np.float32,
            )
            accum_uncertainty += step_weight * np.asarray(
                next_uncertainty, dtype=np.float32
            ).reshape(-1)
        terminal_latents = latent_step
        support_penalty = (accum_support / max(total_weight, 1e-6)).astype(np.float32, copy=False)
        uncertainty_penalty = (accum_uncertainty / max(total_weight, 1e-6)).astype(
            np.float32, copy=False
        )

    if goal_latent is None:
        current_goal_l2 = 0.0
        goal_dists = np.zeros((len(candidates),), dtype=np.float32)
        progress = np.zeros((len(candidates),), dtype=np.float32)
    else:
        current_goal_l2 = float(np.linalg.norm(current_latent - goal_latent))
        goal_dists = np.sqrt(
            np.square(terminal_latents - goal_latent.reshape(1, -1)).sum(axis=1)
        ).astype(np.float32, copy=False)
        progress = (current_goal_l2 - goal_dists).astype(np.float32, copy=False)
    action_penalty = np.asarray(
        [
            action_ood(summary_actions[idx], summary_mean, summary_std)
            for idx in range(len(candidates))
        ],
        dtype=np.float32,
    )
    policy_dev = np.asarray(
        [
            float(np.sqrt(np.mean(np.square(candidate_chunk - candidates[0][2]))))
            for _, _, candidate_chunk in candidates
        ],
        dtype=np.float32,
    )
    norm_progress = normalize_term("progress", progress, resolved.term_calibration)
    norm_support = normalize_term("support_penalty", support_penalty, resolved.term_calibration)
    norm_action = normalize_term("action_ood", action_penalty, resolved.term_calibration)
    norm_dev = normalize_term("policy_deviation", policy_dev, resolved.term_calibration)
    norm_unc = normalize_term(
        "transition_uncertainty", uncertainty_penalty, resolved.term_calibration
    )

    scores = (
        (float(resolved.goal_weight) * norm_progress)
        - (float(resolved.support_weight) * norm_support)
        - (float(resolved.action_ood_weight) * norm_action)
        - (float(resolved.policy_deviation_weight) * norm_dev)
        - (float(resolved.uncertainty_weight) * norm_unc)
    ).astype(np.float32, copy=False)

    return {
        "current_goal_l2": np.asarray([current_goal_l2], dtype=np.float32),
        "goal_dists": goal_dists,
        "progress": progress,
        "support_penalty": support_penalty,
        "action_penalty": action_penalty,
        "policy_dev": policy_dev,
        "uncertainty_penalty": uncertainty_penalty,
        "norm_progress": norm_progress,
        "norm_support": norm_support,
        "norm_action": norm_action,
        "norm_dev": norm_dev,
        "norm_unc": norm_unc,
        "scores": scores,
    }


def load_frozen_candidate_pool(
    run_dir: Path,
    *,
    expected_k: int | None = None,
) -> dict[str, list[tuple[str, str | None, np.ndarray]]]:
    """Load a frozen policy candidate artifact without discarding provenance.

    The pool size K is inferred from the first row and every subsequent window must
    agree.  Passing ``expected_k`` additionally pins K to a caller-supplied value, so
    a run configured for K=8 cannot silently consume a K=5 pool.
    """
    candidates_path = Path(run_dir) / "candidates.jsonl"
    if not candidates_path.exists():
        raise FileNotFoundError(f"candidates.jsonl not found in {run_dir}")
    if expected_k is not None and int(expected_k) < 1:
        raise ValueError(f"expected_k must be >= 1, got {expected_k}")
    by_window: dict[str, list[tuple[str, str | None, np.ndarray]]] = {}
    size_histogram: dict[int, int] = {}
    resolved_k: int | None = None if expected_k is None else int(expected_k)
    with candidates_path.open("r", encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            window_id = str(row.get("window_id", ""))
            if not window_id:
                raise ValueError(f"Candidate row {line_number} has no window_id")
            if window_id in by_window:
                raise ValueError(f"Duplicate candidate window_id: {window_id}")
            candidates = row.get("candidates", [])
            if not isinstance(candidates, list) or not candidates:
                raise ValueError(
                    f"Candidate window {window_id} has no candidate list "
                    f"(got {type(candidates).__name__})"
                )
            size_histogram[len(candidates)] = size_histogram.get(len(candidates), 0) + 1
            if resolved_k is None:
                resolved_k = len(candidates)
            if len(candidates) != resolved_k:
                raise ValueError(
                    f"Ragged candidate pool in {candidates_path}: window {window_id} has "
                    f"{len(candidates)} candidates, expected {resolved_k}"
                    + (" (pinned by expected_k)" if expected_k is not None else "")
                    + f". Observed size histogram: {dict(sorted(size_histogram.items()))}"
                )
            parsed: list[tuple[str, str | None, np.ndarray]] = []
            for candidate_index, candidate in enumerate(candidates):
                chunk = np.asarray(candidate["chunk"], dtype=np.float32)
                if chunk.ndim != 2 or not np.all(np.isfinite(chunk)):
                    raise ValueError(
                        f"Candidate {candidate_index} for {window_id} has invalid shape/values"
                    )
                parsed.append(
                    (
                        str(candidate["source"]),
                        (
                            None
                            if candidate.get("reference_window_id") is None
                            else str(candidate["reference_window_id"])
                        ),
                        chunk,
                    )
                )
            by_window[window_id] = parsed
    if not by_window:
        raise ValueError(f"Candidate pool {candidates_path} contains no windows")
    return by_window


def load_diffusion_candidates(
    run_dir: Path,
    *,
    expected_k: int | None = None,
) -> dict[str, list[np.ndarray]]:
    """Compatibility loader for pre-computed DP B1 candidates.

    Returns {window_id: [chunk_0, ..., chunk_{K-1}]} where each chunk is (pred_len, action_dim).
    """
    return {
        window_id: [chunk for _, _, chunk in candidates]
        for window_id, candidates in load_frozen_candidate_pool(
            run_dir, expected_k=expected_k
        ).items()
    }


def load_decisions_by_window(run_dir: Path) -> dict[str, dict[str, Any]]:
    decision_path = Path(run_dir) / "decisions.jsonl"
    if not decision_path.exists():
        raise FileNotFoundError(f"Missing decisions.jsonl in candidate manifest run: {run_dir}")
    rows: dict[str, dict[str, Any]] = {}
    with decision_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            window_id = str(payload.get("window_id", "")).strip()
            if window_id:
                rows[window_id] = payload
    return rows


def load_training_config(checkpoint: dict[str, Any]) -> dict[str, Any]:
    cfg = checkpoint.get("config")
    if not isinstance(cfg, dict):
        raise ValueError("Checkpoint missing training config")
    return cfg


def window_id_from_row(meta: dict[str, Any]) -> str:
    return f"{meta['task']}/{meta['episode_id']}/{int(meta['t0'])}"


def parse_mask_features(conditioning_path: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with Path(conditioning_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            summary = payload.get("mask_summary")
            if not isinstance(summary, dict):
                summary = {}
            out[str(payload.get("window_id", ""))] = np.asarray(
                [
                    float(summary.get("num_frames", 0.0)),
                    float(summary.get("num_boxes", 0.0)),
                    float(summary.get("num_masks", 0.0)),
                ],
                dtype=np.float32,
            )
    return out


def candidate_rows_from_manifest_decision(
    *,
    window_id: str,
    manifest_payload: Mapping[str, Any],
    current_act_chunk: np.ndarray,
    windows_by_id: Mapping[str, Any],
    data_cfg: IndexedPolicyDataConfig,
) -> list[tuple[str, str | None, np.ndarray]]:
    rows: list[tuple[str, str | None, np.ndarray]] = [
        ("act", None, np.array(current_act_chunk, dtype=np.float32, copy=True))
    ]
    seen_sources = {"act"}
    for candidate in manifest_payload.get("candidate_decompositions", ()):
        source = str(candidate.get("source", "")).strip()
        if not source or source in seen_sources or source == "act":
            continue
        reference_window_id = str(candidate.get("reference_window_id", "")).strip()
        if not reference_window_id:
            continue
        reference_window = windows_by_id.get(reference_window_id)
        if reference_window is None:
            continue
        chunk, _ = future_action_chunk_from_window(reference_window, data_cfg)
        rows.append((source, reference_window_id, np.array(chunk, dtype=np.float32, copy=False)))
        seen_sources.add(source)
    return rows


def load_world_model_runtime(
    world_model_dir: Path,
) -> tuple[np.memmap, list[str], dict[str, int], dict[str, np.ndarray], dict[tuple[str, str], str]]:
    embeddings = np.load(Path(world_model_dir) / "embeddings.npy", mmap_mode="r")
    window_ids = [
        line.strip()
        for line in (Path(world_model_dir) / "window_ids.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    if int(embeddings.shape[0]) != len(window_ids):
        raise ValueError(
            f"World-model row mismatch: embeddings={embeddings.shape[0]} ids={len(window_ids)}"
        )
    id_to_idx = {window_id: idx for idx, window_id in enumerate(window_ids)}
    mask_by_id = parse_mask_features(Path(world_model_dir) / "conditioning.jsonl")
    goal_by_episode: dict[tuple[str, str], str] = {}
    for window_id in window_ids:
        task, episode_id, _ = window_id.split("/", 2)
        goal_by_episode[(task, episode_id)] = window_id
    return embeddings, window_ids, id_to_idx, mask_by_id, goal_by_episode


def load_selection_config(path: str | None) -> dict[str, Any]:
    if path is None:
        return {}
    payload = json.loads(Path(str(path)).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid selection config at {path}")
    return payload


def apply_selection_config(config: PolicyGuardConfig) -> PolicyGuardConfig:
    from dataclasses import replace

    payload = load_selection_config(config.selection_config)
    if not payload:
        return config
    updated = config
    for key in (
        "candidate_source",
        "planner_parameterization",
        "planner_num_samples",
        "planner_iterations",
        "planner_elite_fraction",
        "planner_return_topk",
        "planner_noise_scale",
        "planner_min_std_scale",
        "planner_std_decay",
        "planner_basis_rank",
        "planner_seed",
        "selection_mode",
        "retrieval_metric",
        "retrieval_topk",
        "bank_windows_per_task",
        "goal_weight",
        "support_weight",
        "action_ood_weight",
        "policy_deviation_weight",
        "action_repr",
        "override_margin",
        "max_policy_deviation",
        "min_progress_gain_over_act",
        "max_support_increase_over_act",
        "max_action_ood_increase_over_act",
        "max_uncertainty_increase_over_act",
        "uncertainty_weight",
        "uncertainty_threshold",
        "term_calibration",
    ):
        if key in payload:
            field = PolicyGuardConfig.__dataclass_fields__[key]
            default = field.default
            current = getattr(updated, key)
            if current == default:
                updated = replace(updated, **{key: payload[key]})
    return updated


def zscore(values: np.ndarray) -> np.ndarray:
    from wm_candidate_selection.policy.guard.comparison_utils import zscore as shared_zscore

    return shared_zscore(np.asarray(values, dtype=np.float32).reshape(-1))


def hybrid_retrieval_scores(
    *,
    current_latent: np.ndarray,
    current_state: np.ndarray,
    current_mask: np.ndarray,
    entries: Sequence[_BankEntry],
    candidate_ids: Sequence[int],
) -> np.ndarray:
    latent_d = np.asarray(
        [
            float(np.sqrt(np.mean(np.square(entries[int(idx)].latent - current_latent))))
            for idx in candidate_ids
        ],
        dtype=np.float32,
    )
    state_d = np.asarray(
        [
            float(np.sqrt(np.mean(np.square(entries[int(idx)].current_state - current_state))))
            for idx in candidate_ids
        ],
        dtype=np.float32,
    )
    mask_d = np.asarray(
        [
            float(np.sqrt(np.mean(np.square(entries[int(idx)].mask_vec - current_mask))))
            for idx in candidate_ids
        ],
        dtype=np.float32,
    )
    return (zscore(latent_d) + zscore(state_d) + zscore(mask_d)).astype(np.float32, copy=False)


def build_retrieval_bank(
    *,
    windows: Sequence[Any],
    data_cfg: IndexedPolicyDataConfig,
    embeddings: np.memmap,
    id_to_idx: dict[str, int],
    mask_by_id: Mapping[str, np.ndarray],
    spec: ActionConditioningSpec,
    per_task_limit: int,
) -> tuple[list[_BankEntry], dict[str, list[int]], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(data_cfg.seed))
    shuffled = list(windows)
    rng.shuffle(shuffled)
    per_task: dict[str, int] = {}
    entries: list[_BankEntry] = []
    summary_rows: list[np.ndarray] = []
    action_chunks: list[np.ndarray] = []
    for window in shuffled:
        task = str(window.task)
        if per_task.get(task, 0) >= int(per_task_limit):
            continue
        window_id = f"{window.task}/{window.episode_id}/{int(window.t0)}"
        wm_idx = id_to_idx.get(window_id)
        if wm_idx is None:
            continue
        action_chunk, _ = future_action_chunk_from_window(window, data_cfg)
        current_state = policy_state_from_window(
            window, obs_len=spec.obs_len, action_keys=spec.action_keys
        )
        summary_action = summarize_policy_chunk(
            current_state=current_state, action_chunk=action_chunk, spec=spec
        )
        entries.append(
            _BankEntry(
                window_id=window_id,
                task=task,
                latent=np.array(embeddings[int(wm_idx)], dtype=np.float32, copy=True),
                action_chunk=np.array(action_chunk, dtype=np.float32, copy=True),
                summary_action=np.array(summary_action, dtype=np.float32, copy=True),
                current_state=np.array(current_state, dtype=np.float32, copy=True),
                mask_vec=np.asarray(
                    mask_by_id.get(window_id, np.zeros(3, dtype=np.float32)), dtype=np.float32
                ).reshape(-1),
            )
        )
        summary_rows.append(summary_action)
        action_chunks.append(np.array(action_chunk, dtype=np.float32, copy=True))
        per_task[task] = per_task.get(task, 0) + 1
    if not entries:
        raise RuntimeError(
            "Failed to build a retrieval bank from ACT train windows and world-model latents"
        )
    task_to_indices: dict[str, list[int]] = {}
    for idx, entry in enumerate(entries):
        task_to_indices.setdefault(entry.task, []).append(idx)
    summary_stack = np.stack(summary_rows, axis=0).astype(np.float32, copy=False)
    action_chunk_stack = np.stack(action_chunks, axis=0).astype(np.float32, copy=False)
    return (
        entries,
        task_to_indices,
        summary_stack.mean(axis=0).astype(np.float32, copy=False),
        np.maximum(summary_stack.std(axis=0), 1e-6).astype(np.float32, copy=False),
        action_chunk_stack.mean(axis=0).astype(np.float32, copy=False),
        np.maximum(action_chunk_stack.std(axis=0), 1e-6).astype(np.float32, copy=False),
    )


def select_retrieval_candidates(
    *,
    current_latent: np.ndarray,
    current_state: np.ndarray,
    current_mask: np.ndarray,
    task: str,
    entries: Sequence[_BankEntry],
    task_to_indices: dict[str, list[int]],
    topk: int,
    retrieval_metric: str,
    retrieval_scope: str = "task",
) -> list[_BankEntry]:
    if str(retrieval_scope) not in {"task", "global"}:
        raise ValueError(f"Unsupported retrieval_scope: {retrieval_scope}")
    candidate_ids = (
        list(range(len(entries)))
        if str(retrieval_scope) == "global"
        else task_to_indices.get(str(task), list(range(len(entries))))
    )
    if not candidate_ids:
        return []
    if len(candidate_ids) <= int(topk):
        return [entries[idx] for idx in candidate_ids]
    if str(retrieval_metric) == "hybrid":
        dists = hybrid_retrieval_scores(
            current_latent=current_latent,
            current_state=current_state,
            current_mask=current_mask,
            entries=entries,
            candidate_ids=candidate_ids,
        )
    else:
        latents = np.stack([entries[idx].latent for idx in candidate_ids], axis=0)
        diff = latents - current_latent.reshape(1, -1)
        dists = np.square(diff).sum(axis=1).astype(np.float32, copy=False)
    order = np.argpartition(dists, kth=int(topk) - 1)[: int(topk)]
    order = order[np.argsort(dists[order])]
    return [entries[candidate_ids[int(i)]] for i in order]


def compute_term_calibration(rows: Mapping[str, list[float]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for key, values in rows.items():
        vec = np.asarray(values, dtype=np.float32).reshape(-1)
        out[str(key)] = {
            "mean": float(vec.mean()) if vec.size else 0.0,
            "std": float(max(vec.std(), 1e-6)) if vec.size else 1.0,
        }
    return out


def quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    vec = np.asarray(values, dtype=np.float32)
    return float(np.quantile(vec, q))


def passes_relative_override_constraints(
    *,
    idx: int,
    progress: np.ndarray,
    support_penalty: np.ndarray,
    action_penalty: np.ndarray,
    uncertainty_penalty: np.ndarray,
    resolved: PolicyGuardConfig,
    uncertainty_available: bool,
) -> str | None:
    progress_gain = float(progress[idx] - progress[0])
    if progress_gain < float(resolved.min_progress_gain_over_act):
        return "progress_gain_too_small"
    if resolved.max_support_increase_over_act is not None:
        support_increase = float(support_penalty[idx] - support_penalty[0])
        if support_increase > float(resolved.max_support_increase_over_act):
            return "support_increase_too_large"
    if resolved.max_action_ood_increase_over_act is not None:
        action_increase = float(action_penalty[idx] - action_penalty[0])
        if action_increase > float(resolved.max_action_ood_increase_over_act):
            return "action_ood_increase_too_large"
    if uncertainty_available and resolved.max_uncertainty_increase_over_act is not None:
        uncertainty_increase = float(uncertainty_penalty[idx] - uncertainty_penalty[0])
        if uncertainty_increase > float(resolved.max_uncertainty_increase_over_act):
            return "uncertainty_increase_too_large"
    return None


def frozen_candidate_pool_k(pool: dict[str, list[tuple[str, str | None, np.ndarray]]]) -> int:
    """Return the verified pool size K of an already-loaded frozen candidate pool."""
    if not pool:
        raise ValueError("Cannot resolve K from an empty candidate pool")
    sizes = {len(candidates) for candidates in pool.values()}
    if len(sizes) != 1:
        raise ValueError(f"Candidate pool is ragged; observed sizes {sorted(sizes)}")
    return int(sizes.pop())
