"""Numerical helpers for retained EgoDex analysis."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

METRICS = {
    "translation_l2": "selected_immediate_translation_l2",
    "endpoint_translation_l2": "selected_immediate_endpoint_translation_l2",
    "rotation_deg_mean": "selected_immediate_rotation_deg_mean",
}


def _pinned_complete(root: Path, expected_windows: int) -> Path:
    manifest = json.loads((root / "manifest.json").read_text())
    if int(manifest.get("num_windows", 0)) != expected_windows:
        raise ValueError(f"Incomplete explicitly pinned run: {root}")
    return root


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _bootstrap_ci(episode_deltas: list[float], *, replicates: int, seed: int) -> list[float]:
    values = np.asarray(episode_deltas, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    draws = []
    remaining = int(replicates)
    while remaining > 0:
        count = min(128, remaining)
        draws.append(rng.choice(values, size=(count, len(values)), replace=True).mean(axis=1))
        remaining -= count
    low, high = np.quantile(np.concatenate(draws), [0.025, 0.975])
    return [float(low), float(high)]


def _summarise_rows(
    rows: list[dict[str, Any]],
    *,
    tie_epsilon: float,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "windows": int(len(rows)),
        "episodes": int(len({row["episode_key"] for row in rows})),
        "tasks": int(len({row["task"] for row in rows})),
    }
    for metric in METRICS:
        baseline = np.asarray([row[f"baseline_{metric}"] for row in rows], dtype=np.float64)
        candidate = np.asarray([row[f"candidate_{metric}"] for row in rows], dtype=np.float64)
        delta = candidate - baseline
        wins = delta < -float(tie_epsilon)
        ties = np.abs(delta) <= float(tie_epsilon)
        losses = delta > float(tie_epsilon)
        by_episode: dict[str, list[float]] = defaultdict(list)
        for row, value in zip(rows, delta.tolist()):
            by_episode[row["episode_key"]].append(float(value))
        episode_deltas = [float(np.mean(values)) for values in by_episode.values()]
        out[metric] = {
            "baseline_mean": float(baseline.mean()),
            "candidate_mean": float(candidate.mean()),
            "relative_change_percent": float(
                100.0 * (candidate.mean() / max(baseline.mean(), 1e-12) - 1.0)
            ),
            "paired_delta_mean": float(delta.mean()),
            "win_rate": float(wins.mean()),
            "tie_rate": float(ties.mean()),
            "loss_rate": float(losses.mean()),
            "episode_macro_delta_mean": float(np.mean(episode_deltas)),
            "episode_macro_delta_95ci": _bootstrap_ci(
                episode_deltas, replicates=int(bootstrap_replicates), seed=int(bootstrap_seed)
            ),
        }
    return out


def _aggregate_seed_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    aggregate_metrics: dict[str, Any] = {}
    for metric in METRICS:
        metric_rows = [row["metrics"][metric] for row in rows]
        aggregate_metrics[metric] = {
            key: float(np.mean([item[key] for item in metric_rows]))
            for key in (
                "baseline_mean",
                "candidate_mean",
                "relative_change_percent",
                "paired_delta_mean",
                "win_rate",
                "tie_rate",
                "loss_rate",
                "episode_macro_delta_mean",
            )
        }
        aggregate_metrics[metric]["candidate_seed_sd"] = float(
            np.std([item["candidate_mean"] for item in metric_rows], ddof=1)
        )
        aggregate_metrics[metric]["paired_delta_seed_sd"] = float(
            np.std([item["paired_delta_mean"] for item in metric_rows], ddof=1)
        )
        aggregate_metrics[metric]["candidate_better_seed_count"] = int(
            sum((item["paired_delta_mean"] < 0.0 for item in metric_rows))
        )
    return aggregate_metrics


def _markdown(
    summary: list[dict[str, Any]],
    pairwise_summary: list[dict[str, Any]],
    provenance_errors: list[str],
) -> str:
    lines = [
        "# V-JEPA2-AC Curriculum Downstream Validation",
        "",
        "Training-derived validation only. Canonical test not used.",
        "",
        "## Provenance",
        "",
        f"- Errors: {len(provenance_errors)}",
    ]
    lines.extend((f"- {error}" for error in provenance_errors))
    lines.extend(
        [
            "",
            "## Overall",
            "",
            "| Condition | Branch | Translation | Δ % | Win | Tie | Loss | Endpoint | Rotation |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary:
        if row["stratum"] != "all":
            continue
        translation = row["metrics"]["translation_l2"]
        endpoint = row["metrics"]["endpoint_translation_l2"]
        rotation = row["metrics"]["rotation_deg_mean"]
        lines.append(
            f"| {row['condition']} | "
            f"{row['branch'].upper()} | "
            f"{translation['candidate_mean']:.6f} | "
            f"{translation['relative_change_percent']:+.2f}% | "
            f"{translation['win_rate']:.3f} | "
            f"{translation['tie_rate']:.3f} | "
            f"{translation['loss_rate']:.3f} | "
            f"{endpoint['candidate_mean']:.6f} | "
            f"{rotation['candidate_mean']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Direct curriculum comparisons",
            "",
            (
                "Negative delta favours cumulative replay (C). Seed wins count how"
                " many of three seeds favour C."
            ),
            "",
            (
                "| Comparison | Branch | Metric | Baseline mean | C mean | C − bas"
                "eline | Δ % | C better seeds |"
            ),
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in pairwise_summary:
        if row["stratum"] != "all":
            continue
        for metric in METRICS:
            values = row["metrics"][metric]
            lines.append(
                f"| {row['comparison']} | "
                f"{row['branch'].upper()} | "
                f"{metric} | "
                f"{values['baseline_mean']:.6f} | "
                f"{values['candidate_mean']:.6f} | "
                f"{values['paired_delta_mean']:+.6f} | "
                f"{values['relative_change_percent']:+.3f}% | "
                f"{values['candidate_better_seed_count']}/3 |"
            )
    lines.extend(
        [
            "",
            "## Task-introduction strata",
            "",
            "| Condition | Branch | Stratum | Translation Δ % | Endpoint Δ % | Rotation Δ % |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for row in summary:
        if row["stratum"] == "all":
            continue
        metrics = row["metrics"]
        lines.append(
            f"| {row['condition']} | "
            f"{row['branch'].upper()} | "
            f"{row['stratum']} | "
            f"{metrics['translation_l2']['relative_change_percent']:+.2f}% | "
            f"{metrics['endpoint_translation_l2']['relative_change_percent']:+.2f}% | "
            f"{metrics['rotation_deg_mean']['relative_change_percent']:+.2f}% |"
        )
    lines.append("")
    return "\n".join(lines)
