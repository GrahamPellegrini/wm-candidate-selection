"""Numerical helpers for retained EgoDex analysis."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

METRICS = (
    "translation_l2",
    "endpoint_translation_l2",
    "rotation_deg_mean",
    "velocity_l2",
    "acceleration_l2",
    "path_length_error",
    "straightness_error",
    "oversmoothing_gap",
    "turning_point_error",
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _require_unique_ids(
    rows: Sequence[Mapping[str, Any]], *, expected: int, label: str
) -> dict[str, Mapping[str, Any]]:
    by_id = {str(row["window_id"]): row for row in rows}
    if len(rows) != int(expected) or len(by_id) != int(expected):
        raise ValueError(
            f"{label} coverage mismatch: rows={len(rows)} unique={len(by_id)} "
            f"expected={int(expected)}"
        )
    return by_id


def _cluster_mean_ci(
    values: np.ndarray, clusters: Sequence[str], *, replicates: int, seed: int
) -> list[float]:
    cluster_names = sorted(set((str(value) for value in clusters)))
    cluster_index = {name: idx for idx, name in enumerate(cluster_names)}
    sums = np.zeros(len(cluster_names), dtype=np.float64)
    counts = np.zeros(len(cluster_names), dtype=np.int64)
    for value, cluster in zip(values.tolist(), clusters):
        idx = cluster_index[str(cluster)]
        sums[idx] += float(value)
        counts[idx] += 1
    rng = np.random.default_rng(int(seed))
    draws: list[np.ndarray] = []
    remaining = int(replicates)
    while remaining > 0:
        batch = min(128, remaining)
        sampled = rng.integers(0, len(cluster_names), size=(batch, len(cluster_names)))
        draws.append(sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1))
        remaining -= batch
    low, high = np.quantile(np.concatenate(draws), [0.025, 0.975])
    return [float(low), float(high)]


def _macro_bootstrap_ci(
    values: np.ndarray, clusters: Sequence[str], *, replicates: int, seed: int
) -> list[float]:
    grouped: dict[str, list[float]] = {}
    for value, cluster in zip(values.tolist(), clusters):
        grouped.setdefault(str(cluster), []).append(float(value))
    means = np.asarray([np.mean(grouped[key]) for key in sorted(grouped)], dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    draws: list[np.ndarray] = []
    remaining = int(replicates)
    while remaining > 0:
        batch = min(128, remaining)
        sampled = rng.integers(0, len(means), size=(batch, len(means)))
        draws.append(means[sampled].mean(axis=1))
        remaining -= batch
    low, high = np.quantile(np.concatenate(draws), [0.025, 0.975])
    return [float(low), float(high)]


def summarise_metric(
    baseline: np.ndarray,
    candidate: np.ndarray,
    *,
    episodes: Sequence[str],
    tasks: Sequence[str],
    tie_epsilon: float,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    delta = np.asarray(candidate, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    wins = delta < -float(tie_epsilon)
    ties = np.abs(delta) <= float(tie_epsilon)
    losses = delta > float(tie_epsilon)
    std = float(np.std(delta, ddof=1))
    return {
        "baseline_mean": float(np.mean(baseline)),
        "candidate_mean": float(np.mean(candidate)),
        "paired_delta_mean": float(np.mean(delta)),
        "paired_delta_median": float(np.median(delta)),
        "relative_change_percent": float(
            100.0 * (float(np.mean(candidate)) / max(float(np.mean(baseline)), 1e-12) - 1.0)
        ),
        "win_rate": float(np.mean(wins)),
        "tie_rate": float(np.mean(ties)),
        "loss_rate": float(np.mean(losses)),
        "win_count": int(np.sum(wins)),
        "tie_count": int(np.sum(ties)),
        "loss_count": int(np.sum(losses)),
        "paired_cohen_dz": None if std == 0.0 else float(np.mean(delta) / std),
        "episode_clustered_window_mean_95ci": _cluster_mean_ci(
            delta, episodes, replicates=int(bootstrap_replicates), seed=int(bootstrap_seed)
        ),
        "episode_macro_delta_mean": float(
            np.mean(
                [
                    np.mean(delta[np.asarray(episodes) == episode])
                    for episode in sorted(set(episodes))
                ]
            )
        ),
        "episode_macro_delta_95ci": _macro_bootstrap_ci(
            delta, episodes, replicates=int(bootstrap_replicates), seed=int(bootstrap_seed) + 1
        ),
        "task_macro_delta_mean": float(
            np.mean([np.mean(delta[np.asarray(tasks) == task]) for task in sorted(set(tasks))])
        ),
        "task_macro_delta_95ci": _macro_bootstrap_ci(
            delta, tasks, replicates=int(bootstrap_replicates), seed=int(bootstrap_seed) + 2
        ),
    }


def _summarise_pair(
    baseline_rows: Sequence[Mapping[str, Any]],
    candidate_rows: Sequence[Mapping[str, Any]],
    *,
    baseline_prefix: str,
    candidate_prefix: str,
    tie_epsilon: float,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    episodes = [f"{row['task']}/{row['episode_id']}" for row in candidate_rows]
    tasks = [str(row["task"]) for row in candidate_rows]
    metrics: dict[str, Any] = {}
    for idx, metric in enumerate(METRICS):
        baseline = np.asarray(
            [float(row[f"{baseline_prefix}_{metric}"]) for row in baseline_rows], dtype=np.float64
        )
        candidate = np.asarray(
            [float(row[f"{candidate_prefix}_{metric}"]) for row in candidate_rows], dtype=np.float64
        )
        metrics[metric] = summarise_metric(
            baseline,
            candidate,
            episodes=episodes,
            tasks=tasks,
            tie_epsilon=float(tie_epsilon),
            bootstrap_replicates=int(bootstrap_replicates),
            bootstrap_seed=int(bootstrap_seed) + idx * 100,
        )
    return {
        "windows": int(len(candidate_rows)),
        "episodes": int(len(set(episodes))),
        "tasks": int(len(set(tasks))),
        "metrics": metrics,
    }


def _validate_guard(run_dir: Path, *, branch: str, expected: int) -> dict[str, Any]:
    validation = _load_json(run_dir / "fair_evaluation_validation.json")
    manifest = _load_json(run_dir / "manifest.json")
    decisions = _load_jsonl(run_dir / "decisions.jsonl")
    _require_unique_ids(decisions, expected=expected, label=branch)
    errors = list(validation.get("errors", []))
    if validation.get("status") != "valid" or errors:
        raise ValueError(f"{branch} validation failed: {validation}")
    if int(validation.get("decision_windows", -1)) != int(expected):
        raise ValueError(f"{branch} validation window mismatch")
    if str(validation.get("support_role")) != "training_only":
        raise ValueError(f"{branch} is not training-only support")
    if bool(manifest.get("candidate_selection_uses_future_frames")):
        raise ValueError(f"{branch} used future frames")
    if bool(manifest.get("candidate_selection_uses_target_actions")):
        raise ValueError(f"{branch} used target actions")
    if bool(manifest.get("support_task_scoped")):
        raise ValueError(f"{branch} used task-scoped support")
    return {"validation": validation, "manifest": manifest, "decisions": decisions}


def _selection_summary(
    decisions: Sequence[Mapping[str, Any]], *, allowed_sources: set[str], branch: str
) -> dict[str, Any]:
    selected = [str(row["selected_source"]) for row in decisions]
    unexpected = sorted(set(selected) - allowed_sources)
    if unexpected:
        raise ValueError(f"{branch} selected disallowed candidate sources: {unexpected}")
    return {
        "selected_counts": dict(sorted(Counter(selected).items())),
        "selected_index0_rate": float(
            np.mean([source == "diffusion_transformer_0" for source in selected])
        ),
        "selection_change_from_b1_index0_rate": float(
            np.mean([source != "diffusion_transformer_0" for source in selected])
        ),
    }


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Canonical DexWM Paired Analysis",
        "",
        (
            "Negative deltas favour the candidate branch. The displayed confid"
            "ence interval resamples whole episodes."
        ),
        "",
        (
            "| Comparison | Metric | Reference mean | Candidate mean | Delta |"
            " Change | Win | Tie | Loss | Episode-clustered 95% CI |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = (("b2_vs_b1", "B2 vs B1"), ("b3_vs_b1", "B3 vs B1"), ("b3_vs_b2", "B3 vs B2"))
    for key, label in labels:
        for metric in ("translation_l2", "endpoint_translation_l2", "rotation_deg_mean"):
            values = payload["comparisons"][key]["metrics"][metric]
            ci = values["episode_clustered_window_mean_95ci"]
            lines.append(
                f"| {label} | "
                f"{metric} | "
                f"{values['baseline_mean']:.6f} | "
                f"{values['candidate_mean']:.6f} | "
                f"{values['paired_delta_mean']:+.6f} | "
                f"{values['relative_change_percent']:+.3f}% | "
                f"{values['win_rate']:.3f} | "
                f"{values['tie_rate']:.3f} | "
                f"{values['loss_rate']:.3f} | "
                f"[{ci[0]:+.6f}, {ci[1]:+.6f}] |"
            )
    lines.extend(["", "## Selection changes", ""])
    for branch in ("b2", "b3"):
        values = payload["selection"][branch]
        lines.append(
            f"- {branch.upper()} override rate: "
            f"{values['selection_change_from_b1_index0_rate']:.3%}."
        )
    lines.append(f"- B2/B3 agreement: {payload['selection']['b2_b3_same_candidate_rate']:.3%}.")
    lines.extend(
        [
            "",
            "## Provenance",
            "",
            f"- Expected windows: {payload['expected_windows']}",
            f"- Bootstrap replicates: {payload['bootstrap_replicates']}",
            f"- Bootstrap seed: {payload['bootstrap_seed']}",
            f"- Provenance files hashed: {len(payload['provenance']['files'])}",
            "",
        ]
    )
    return "\n".join(lines)
