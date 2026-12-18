"""Evaluate the training-action prior on a frozen policy pool.

Fixed per-dimension z-score of step deltas against training-only mean/std,
with no learned weights. The bound penalty is computed but excluded from selection.
No latent bank or future frames enter scoring. Target transforms are used only
for reporting after candidate selection.
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

from wm_candidate_selection.cli.training_action_prior_io import (
    ACTION_KEYS,
    METRIC_AVERAGE_KEYS,
    _candidate_tuples,
    _copy_or_link_candidates,
    _infer_output_dir,
    _json_default,
    _load_candidate_rows,
    _parse_path_remap,
    _remap_existing_path,
    _write_json,
    parse_args,
)
from wm_candidate_selection.data.export import _read_bimanual_sequences
from wm_candidate_selection.data.pipeline import load_windows
from wm_candidate_selection.evaluation.provenance import run_provenance
from wm_candidate_selection.policy.guard.guard_runner_config import GuardRunConfig, WindowContext
from wm_candidate_selection.policy.guard.guard_runner_utils import (
    apply_selection_mode,
    build_decision_line,
    compute_window_metrics,
)
from wm_candidate_selection.policy.guard.selection_metrics import baseline_selection_rates
from wm_candidate_selection.policy.shared.data import window_id_of
from wm_candidate_selection.world_model.evaluation_contract import (
    file_sha256,
    resolve_branch_eligibility,
    resolve_candidate_pool_k,
)
from wm_candidate_selection.world_model.training_action_prior import (
    _action_prior,
    _load_action_stats,
)


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    timestamp = args.timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = _infer_output_dir(
        Path(args.output_root), branch=str(args.branch), timestamp=timestamp
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_hash = file_sha256(args.candidates_jsonl)
    if args.expected_candidate_sha256 and candidate_hash != str(args.expected_candidate_sha256):
        raise ValueError(
            f"Frozen candidate hash mismatch: {candidate_hash} != {args.expected_candidate_sha256}"
        )
    rows = _load_candidate_rows(args.candidates_jsonl)
    path_remaps = _parse_path_remap(list(args.path_remap or []))
    loaded_windows = []
    for window in load_windows(args.windows_pkl):
        hdf5_path = _remap_existing_path(Path(window.hdf5_path), path_remaps)
        mp4_path = _remap_existing_path(Path(window.mp4_path), path_remaps)
        loaded_windows.append(replace(window, hdf5_path=hdf5_path, mp4_path=mp4_path))
    windows = {window_id_of(window): window for window in loaded_windows}
    missing = [str(row["window_id"]) for row in rows if str(row["window_id"]) not in windows]
    if missing:
        raise KeyError(
            f"{len(missing)} candidate windows not found in windows_pkl; first={missing[:5]}"
        )

    action_mean, action_std, action_min, action_max = _load_action_stats(args.action_stats)
    action_stats_hash = file_sha256(args.action_stats)

    selection_mode = "best_score" if args.branch == "b2" else "world_model_only"
    pool_k = resolve_candidate_pool_k(rows, source=str(args.candidates_jsonl))
    eligible = resolve_branch_eligibility(
        args.branch, pool_k, b3_eligibility=str(args.b3_eligibility)
    )
    config = GuardRunConfig(
        selection_mode=selection_mode,
        eligible_candidate_indices=eligible,
        support_weight=float(args.support_weight),
        action_ood_weight=float(args.action_ood_weight),
        policy_deviation_weight=float(args.policy_deviation_weight),
        policy_family="diffusion_transformer",
        wm_family="training_action_prior",
        pipeline_name="Training-Action Prior Guard",
        schema_version="wm_candidate_selection.training_action_prior_guard.v1",
    )

    _copy_or_link_candidates(args.candidates_jsonl, output_dir / "candidates.jsonl")
    decision_path = output_dir / "decisions.jsonl"
    timing_path = output_dir / "timing.jsonl"

    metric_sums: defaultdict[str, float] = defaultdict(float)
    selected_counts: Counter[str] = Counter()
    override_counts: Counter[str] = Counter()
    candidate_counts: list[int] = []
    scoring_ms_values: list[float] = []

    with (
        decision_path.open("w", encoding="utf-8") as decisions,
        timing_path.open("w", encoding="utf-8") as timings,
    ):
        for row_index, row in enumerate(rows, start=1):
            window_id = str(row["window_id"])
            window = windows[window_id]
            candidates = _candidate_tuples(row)
            candidate_chunks = [chunk for _, _, chunk in candidates]
            _, tgt_tf, obs_state, _, _ = _read_bimanual_sequences(
                window,
                obs_len=int(args.obs_len),
                pred_len=int(args.pred_len),
                action_keys=ACTION_KEYS,
            )
            score_start = time.perf_counter()
            action_penalty, bound_penalty = _action_prior(
                candidate_chunks,
                current_state=obs_state[-1],
                action_mean=action_mean,
                action_std=action_std,
                action_min=action_min,
                action_max=action_max,
            )
            chunks = np.stack(candidate_chunks, axis=0).astype(np.float32, copy=False)
            policy_dev = np.mean((chunks - chunks[0:1]) ** 2, axis=(1, 2)).astype(
                np.float32, copy=False
            )
            support_penalty = np.zeros(len(candidates), dtype=np.float32)
            uncertainty = np.zeros(len(candidates), dtype=np.float32)
            progress = np.zeros(len(candidates), dtype=np.float32)
            goal_dists = np.zeros(len(candidates), dtype=np.float32)
            scores = (
                -float(args.support_weight) * support_penalty
                - float(args.action_ood_weight) * action_penalty
                - float(args.policy_deviation_weight) * policy_dev
            ).astype(np.float32, copy=False)
            score_ms = (time.perf_counter() - score_start) * 1000.0

            score_data = {
                "progress": progress,
                "support_penalty": support_penalty,
                "action_penalty": action_penalty,
                "action_bound_penalty": bound_penalty,
                "policy_dev": policy_dev,
                "uncertainty_penalty": uncertainty,
                "norm_progress": progress,
                "norm_support": support_penalty,
                "norm_action": action_penalty,
                "norm_dev": policy_dev,
                "norm_unc": uncertainty,
                "goal_dists": goal_dists,
                "current_goal_l2": np.asarray([0.0], dtype=np.float32),
            }
            selected_idx, override_reason = apply_selection_mode(
                candidates=candidates,
                scores=scores,
                score_data=score_data,
                config=config,
            )
            base_metrics = compute_window_metrics(candidates[0][2], tgt_tf, ACTION_KEYS)
            selected_metrics = compute_window_metrics(
                candidates[selected_idx][2], tgt_tf, ACTION_KEYS
            )
            ctx = WindowContext(
                window_id=window_id,
                meta={
                    "task": str(window.task),
                    "episode_id": str(window.episode_id),
                    "t0": int(window.t0),
                    "T": int(window.T),
                },
                candidates=candidates,
                tgt_tf=tgt_tf,
                t0=int(window.t0),
                obs_len=int(args.obs_len),
                pred_len=int(args.pred_len),
                current_state=np.asarray(obs_state[-1], dtype=np.float32),
            )
            decision = build_decision_line(
                ctx=ctx,
                selected_idx=selected_idx,
                override_reason=override_reason,
                scores=scores,
                score_data=score_data,
                base_metrics=base_metrics,
                selected_metrics=selected_metrics,
                config=config,
            )
            decision["training_action_prior"] = {
                "selected_action_bound_penalty": float(bound_penalty[selected_idx]),
                "act_action_bound_penalty": float(bound_penalty[0]),
                "action_stats_sha256": action_stats_hash,
            }
            decisions.write(json.dumps(decision, default=_json_default) + "\n")
            timings.write(
                json.dumps(
                    {
                        "window_id": window_id,
                        "scoring_ms": round(float(score_ms), 6),
                        "total_ms": round(float(score_ms), 6),
                    }
                )
                + "\n"
            )

            for key in METRIC_AVERAGE_KEYS:
                metric_sums[key] += float(decision["metrics"].get(key, 0.0))
            selected_counts[str(decision["selected_source"])] += 1
            override_counts[str(override_reason)] += 1
            candidate_counts.append(len(candidates))
            scoring_ms_values.append(score_ms)

            if int(args.progress_every) > 0 and row_index % int(args.progress_every) == 0:
                print(f"[training-action-prior] {row_index}/{len(rows)} windows", flush=True)

    runtime_seconds = time.perf_counter() - start
    n = max(1, len(rows))
    metrics = {key: float(value / n) for key, value in metric_sums.items()}
    scoring = np.asarray(scoring_ms_values, dtype=np.float64)
    metrics.update(
        {
            "num_windows": len(rows),
            **baseline_selection_rates(selected_counts, num_windows=n),
            "runtime_seconds": float(runtime_seconds),
            "gpu_peak_memory_mb": 0.0,
            "timing": {
                "policy_inference_ms_mean": 0.0,
                "policy_inference_ms_p50": 0.0,
                "policy_inference_ms_p95": 0.0,
                "scoring_ms_mean": float(np.mean(scoring)) if len(scoring) else 0.0,
                "scoring_ms_p50": float(np.percentile(scoring, 50)) if len(scoring) else 0.0,
                "scoring_ms_p95": float(np.percentile(scoring, 95)) if len(scoring) else 0.0,
                "total_ms_mean": float(np.mean(scoring)) if len(scoring) else 0.0,
                "total_ms_p50": float(np.percentile(scoring, 50)) if len(scoring) else 0.0,
                "total_ms_p95": float(np.percentile(scoring, 95)) if len(scoring) else 0.0,
            },
            "candidate_count_mean": float(np.mean(candidate_counts)) if candidate_counts else 0.0,
            "candidate_count_max": int(max(candidate_counts)) if candidate_counts else 0,
            "candidate_count_min": int(min(candidate_counts)) if candidate_counts else 0,
            "selected_counts": dict(sorted(selected_counts.items())),
            "override_reason_counts": dict(sorted(override_counts.items())),
            "policy_family": "diffusion_transformer",
            "wm_family": "training_action_prior",
            "selection_mode": selection_mode,
        }
    )

    manifest = {
        "schema_version": "wm_candidate_selection.training_action_prior_guard.v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "pipeline_name": "Training-Action Prior Guard",
        "policy_family": "diffusion_transformer",
        "wm_family": "training_action_prior",
        "scorer_family": "training_action_prior",
        "policy_branch": "2" if args.branch == "b2" else "3",
        "selection_mode": selection_mode,
        "eligible_candidate_indices": list(eligible),
        "num_windows": len(rows),
        "candidate_count_mean": metrics["candidate_count_mean"],
        "candidate_count_max": metrics["candidate_count_max"],
        "candidate_count_min": metrics["candidate_count_min"],
        "candidate_source": "diffusion_frozen",
        "diffusion_candidates_sha256": candidate_hash,
        "frozen_candidates_sha256": candidate_hash,
        "candidate_selection_uses_future_frames": False,
        "candidate_selection_uses_target_actions": False,
        "goal_source": "none",
        "retrieval_scope": "global",
        "task_label_used_for_retrieval": False,
        "support_split_role": "no_support_bank",
        "support_role": "no_support_bank",
        "support_bank_consulted": False,
        "support_evaluation_episode_overlap_count": 0,
        "support_weight": float(args.support_weight),
        "action_ood_weight": float(args.action_ood_weight),
        "policy_deviation_weight": float(args.policy_deviation_weight),
        "training_action_stats_path": str(Path(args.action_stats).resolve()),
        "training_action_stats_sha256": action_stats_hash,
        "windows_pkl": str(Path(args.windows_pkl).resolve()),
        "candidates_jsonl": str(Path(args.candidates_jsonl).resolve()),
        "path_remap": [{"old": old, "new": new} for old, new in path_remaps],
        "k": int(pool_k),
        "candidate_pool_run_dir": str(Path(args.candidates_jsonl).resolve().parent),
        "candidate_pool_sha256": candidate_hash,
        "frames_include_prediction_horizon": False,
        "encodes_frames": False,
        **run_provenance(
            runner_family="wm_candidate_selection.training_action_prior.v1", seed=int(args.seed)
        ),
    }
    _write_json(output_dir / "manifest.json", manifest)
    _write_json(output_dir / "metrics.json", metrics)
    print(output_dir)


if __name__ == "__main__":
    main()
