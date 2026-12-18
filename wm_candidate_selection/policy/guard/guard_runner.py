"""Generic guard loop shared by all policy + world-model combinations.

Both the V-JEPA2-AC guard (lookahead.py) and the LeWM guard (lewm_guard.py) share
the same output schema, selection-mode logic, timing instrumentation, metric
aggregation, and file-writing boilerplate.  This module extracts that shared
core so each guard only needs to supply a stream of WindowContext objects and
an optional WorldModelScorer.

Usage pattern
-------------
Build the per-window context stream in the guard-specific setup code, then
delegate all per-window output and aggregation to run_guard():

    result = run_guard(
        window_stream=_build_stream(loader, embeddings, ...),
        scorer=Vjepa2AcScorer(adapter),
        config=GuardRunConfig(selection_mode=resolved.selection_mode, ...),
        output_dir=output_dir,
        action_keys=action_keys,
    )
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from wm_candidate_selection.policy.guard.guard_runner_config import (
    GuardRunConfig,
    GuardRunResult,
    WindowContext,
)
from wm_candidate_selection.policy.guard.guard_runner_utils import (
    apply_selection_mode,
    build_decision_line,
    compute_window_metrics,
)
from wm_candidate_selection.protocols import WorldModelScorer
from wm_candidate_selection.utils.timing import aggregate_window_timings

__all__ = [
    "WindowContext",
    "GuardRunConfig",
    "GuardRunResult",
    "apply_selection_mode",
    "build_decision_line",
    "compute_window_metrics",
    "run_guard",
]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_guard(
    *,
    window_stream: Iterable[WindowContext],
    scorer: WorldModelScorer | None,
    config: GuardRunConfig,
    output_dir: Path,
    action_keys: tuple[str, ...],
    manifest_extra: dict[str, Any] | None = None,
) -> GuardRunResult:
    """Run the generic guard loop over a stream of WindowContext objects.

    Each guard (V-JEPA2-AC, LeWM, DexWM, etc.) builds its own window_stream
    from its specific DataLoader / artifact structure, then calls this
    function to handle all output writing, selection-mode logic, timing,
    and metric aggregation.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    decision_path = output_dir / "decisions.jsonl"
    timing_path = output_dir / "timing.jsonl"
    candidates_path = output_dir / "candidates.jsonl"

    summary_rows: list[dict[str, float]] = []
    selected_counts: dict[str, int] = {}
    override_reason_counts: dict[str, int] = {}
    candidate_count_rows: list[int] = []
    timing_rows: list[dict[str, float]] = []
    margin_rows: list[float] = []
    policy_baseline_selected_count = 0
    started_at = time.time()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    total_processed = 0

    with (
        decision_path.open("w", encoding="utf-8") as dh,
        timing_path.open("w", encoding="utf-8") as th,
        candidates_path.open("w", encoding="utf-8") as ch,
    ):
        for ctx in window_stream:
            candidates = ctx.candidates
            if not candidates:
                continue

            # Write frozen candidate pool so downstream branches (B2/B3) can load it.
            ch.write(
                json.dumps(
                    {
                        "window_id": ctx.window_id,
                        "candidates": [
                            {"source": src, "chunk": np.asarray(chunk, dtype=np.float32).tolist()}
                            for src, _, chunk in candidates
                        ],
                    }
                )
                + "\n"
            )

            # --- score candidates ---
            _scoring_t0 = time.perf_counter()
            if scorer is not None and config.selection_mode != "policy_only":
                if hasattr(scorer, "prepare_window"):
                    scorer.prepare_window(ctx)
                score_data = scorer.score_candidates(
                    current_latent=ctx.current_latent,
                    candidates=candidates,
                    support_latents=ctx.support_latents,
                    current_state=ctx.current_state,
                    current_mask=ctx.current_mask,
                    goal_latent=ctx.goal_latent,
                    config=config,
                )
            else:
                score_data = {"scores": np.zeros(len(candidates), dtype=np.float32)}

            scores = np.asarray(score_data["scores"], dtype=np.float32)
            if scores.shape[0] != len(candidates):
                raise ValueError(
                    f"Scorer returned {scores.shape[0]} scores for "
                    f"{len(candidates)} candidates in window {ctx.window_id}"
                )
            if not np.all(np.isfinite(scores)):
                raise ValueError(f"Scorer returned non-finite scores in window {ctx.window_id}")

            # --- selection mode ---
            selected_idx, override_reason = apply_selection_mode(
                candidates=candidates,
                scores=scores,
                score_data=score_data,
                config=config,
            )
            scoring_ms = (time.perf_counter() - _scoring_t0) * 1000.0

            # --- offline metrics ---
            act_chunk = np.asarray(candidates[0][2], dtype=np.float32)
            selected_chunk = np.asarray(candidates[selected_idx][2], dtype=np.float32)
            if ctx.tgt_tf is not None:
                base_metrics = compute_window_metrics(act_chunk, ctx.tgt_tf, action_keys)
                selected_metrics = compute_window_metrics(selected_chunk, ctx.tgt_tf, action_keys)
            else:
                base_metrics = {}
                selected_metrics = {}

            # --- build and write decision ---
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
            dh.write(json.dumps(decision) + "\n")

            # --- timing ---
            _tw: dict[str, Any] = {
                "window_id": ctx.window_id,
                "policy_inference_ms": round(float(ctx.policy_inference_ms), 3),
                "scoring_ms": round(float(scoring_ms), 3),
                "total_ms": round(float(ctx.policy_inference_ms + scoring_ms), 3),
            }
            th.write(json.dumps(_tw) + "\n")
            timing_rows.append({k: v for k, v in _tw.items() if isinstance(v, float)})

            # --- accumulate ---
            best_source = candidates[selected_idx][0]
            selected_counts[best_source] = selected_counts.get(best_source, 0) + 1
            if selected_idx == 0:
                policy_baseline_selected_count += 1
            override_reason_counts[override_reason] = (
                override_reason_counts.get(override_reason, 0) + 1
            )
            eligible_count = (
                len(candidates)
                if config.eligible_candidate_indices is None
                else len(config.eligible_candidate_indices)
            )
            candidate_count_rows.append(int(eligible_count))
            row_metrics = decision["metrics"]
            summary_rows.append(
                {k: float(v) for k, v in row_metrics.items() if isinstance(v, (int, float))}
            )
            margin_rows.append(float(scores[int(np.argsort(-scores)[0])] - scores[0]))
            total_processed += 1

            if total_processed % int(config.progress_every) == 0:
                act_rate = policy_baseline_selected_count / max(1, total_processed)
                print(
                    f"[guard] {total_processed} windows | act_rate={act_rate:.3f} | "
                    f"sel={best_source} | mode={config.selection_mode}",
                    flush=True,
                )

    if not summary_rows:
        raise RuntimeError("Guard run produced no decisions")

    # --- aggregate metrics ---
    metrics_summary: dict[str, Any] = {
        key: float(np.mean([row[key] for row in summary_rows if key in row]))
        for key in summary_rows[0]
    }
    metrics_summary["num_windows"] = int(total_processed)
    metrics_summary["act_selected_rate"] = float(
        policy_baseline_selected_count / max(1, total_processed)
    )
    metrics_summary["non_act_selected_rate"] = float(1.0 - metrics_summary["act_selected_rate"])
    metrics_summary["runtime_seconds"] = float(time.time() - started_at)
    metrics_summary["gpu_peak_memory_mb"] = (
        round(float(torch.cuda.max_memory_allocated()) / (1024**2), 1)
        if torch.cuda.is_available()
        else None
    )
    metrics_summary["timing"] = aggregate_window_timings(timing_rows)
    metrics_summary["candidate_count_mean"] = float(np.mean(candidate_count_rows))
    metrics_summary["candidate_count_max"] = int(max(candidate_count_rows))
    metrics_summary["candidate_count_min"] = int(min(candidate_count_rows))
    metrics_summary["selected_counts"] = {
        str(k): int(v) for k, v in sorted(selected_counts.items())
    }
    metrics_summary["override_reason_counts"] = {
        str(k): int(v) for k, v in sorted(override_reason_counts.items())
    }
    metrics_summary["policy_family"] = str(config.policy_family)
    metrics_summary["wm_family"] = str(config.wm_family)
    metrics_summary["selection_mode"] = str(config.selection_mode)

    controller_family = (
        "policy_only"
        if config.selection_mode == "policy_only"
        else "world_model_only"
        if config.selection_mode == "world_model_only"
        else "policy_plus_world_model"
    )
    policy_branch = (
        "1"
        if config.selection_mode == "policy_only"
        else "3"
        if config.selection_mode == "world_model_only"
        else "2"
    )

    manifest: dict[str, Any] = {
        "schema_version": str(config.schema_version),
        "pipeline_name": str(config.pipeline_name),
        "policy_family": str(config.policy_family),
        "wm_family": str(config.wm_family),
        "selection_mode": str(config.selection_mode),
        "controller_family": controller_family,
        "policy_branch": policy_branch,
        "action_keys": list(action_keys),
        "num_windows": int(total_processed),
        "candidate_count_mean": float(metrics_summary["candidate_count_mean"]),
        "eligible_candidate_indices": (
            None
            if config.eligible_candidate_indices is None
            else [int(index) for index in config.eligible_candidate_indices]
        ),
        "decisions_path": str(decision_path),
        "timing_path": str(timing_path),
        "candidates_path": str(candidates_path),
        "candidates_sha256": _file_sha256(candidates_path),
        "metrics_path": str(output_dir / "metrics.json"),
        "runtime_seconds": float(metrics_summary["runtime_seconds"]),
    }
    if manifest_extra:
        manifest.update(manifest_extra)

    (output_dir / "metrics.json").write_text(
        json.dumps(metrics_summary, indent=2), encoding="utf-8"
    )
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return GuardRunResult(
        output_dir=output_dir,
        metrics_summary=metrics_summary,
        num_windows=total_processed,
        timing_path=timing_path,
        decision_path=decision_path,
    )
