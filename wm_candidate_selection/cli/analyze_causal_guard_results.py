"""Analyze causal guard results: command arguments and benchmark operation."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

METRICS = {
    "translation_l2": ("act_immediate_translation_l2", "selected_immediate_translation_l2"),
    "endpoint_translation_l2": (
        "act_immediate_endpoint_translation_l2",
        "selected_immediate_endpoint_translation_l2",
    ),
    "rotation_deg_mean": (
        "act_immediate_rotation_deg_mean",
        "selected_immediate_rotation_deg_mean",
    ),
    "loss_total": ("act_immediate_loss_total", "selected_immediate_loss_total"),
}


def _cluster_ci(
    values: np.ndarray, cluster_ids: list[str], *, samples: int, seed: int
) -> list[float]:
    by_cluster: dict[str, list[float]] = defaultdict(list)
    for cluster_id, value in zip(cluster_ids, values.tolist(), strict=True):
        by_cluster[cluster_id].append(float(value))
    clusters = sorted(by_cluster)
    arrays = [np.asarray(by_cluster[cluster], dtype=np.float64) for cluster in clusters]
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=np.float64)
    for sample_index in range(samples):
        chosen = rng.integers(0, len(arrays), size=len(arrays))
        means[sample_index] = np.mean(np.concatenate([arrays[index] for index in chosen]))
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def _analyze_run(run_dir: Path, *, samples: int, seed: int) -> dict[str, Any]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    validation = json.loads(
        (run_dir / "fair_evaluation_validation.json").read_text(encoding="utf-8")
    )
    if validation.get("status") != "valid":
        raise ValueError(f"Run is not causally valid: {run_dir}")
    rows = [
        json.loads(line)
        for line in (run_dir / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    episode_ids = [
        f"{row['meta'].get('task', '')}/{row['meta'].get('episode_id', '')}" for row in rows
    ]
    task_ids = [str(row["meta"].get("task", "")) for row in rows]
    result: dict[str, Any] = {
        "run_dir": str(run_dir),
        "branch": manifest.get("policy_branch"),
        "policy_family": manifest.get("policy_family"),
        "scorer_family": manifest.get("scorer_family"),
        "wm_family": manifest.get("wm_family"),
        "num_windows": len(rows),
        "num_episodes": len(set(episode_ids)),
        "num_tasks": len(set(task_ids)),
        "act_selected_rate": json.loads((run_dir / "metrics.json").read_text(encoding="utf-8")).get(
            "act_selected_rate"
        ),
        "metrics": {},
    }
    for name, (baseline_key, selected_key) in METRICS.items():
        baseline = np.asarray(
            [float(row["metrics"][baseline_key]) for row in rows], dtype=np.float64
        )
        selected = np.asarray(
            [float(row["metrics"][selected_key]) for row in rows], dtype=np.float64
        )
        delta = selected - baseline
        tolerance = 1e-12
        std = float(np.std(delta, ddof=1)) if len(delta) > 1 else 0.0
        result["metrics"][name] = {
            "baseline_mean": float(np.mean(baseline)),
            "selected_mean": float(np.mean(selected)),
            "delta_mean": float(np.mean(delta)),
            "delta_median": float(np.median(delta)),
            "relative_delta_percent": float(100.0 * np.mean(delta) / np.mean(baseline))
            if float(np.mean(baseline)) != 0.0
            else None,
            "paired_effect_dz": float(np.mean(delta) / std) if std > 0.0 else 0.0,
            "win_rate": float(np.mean(delta < -tolerance)),
            "tie_rate": float(np.mean(np.abs(delta) <= tolerance)),
            "loss_rate": float(np.mean(delta > tolerance)),
            "episode_clustered_mean_95ci": _cluster_ci(
                delta, episode_ids, samples=samples, seed=seed
            ),
            "task_clustered_mean_95ci": _cluster_ci(
                delta, task_ids, samples=samples, seed=seed + 1
            ),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze validated causal guard runs")
    parser.add_argument(
        "--run", action="append", required=True, help="LABEL=/absolute/path/to/validated/run"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    runs: dict[str, Any] = {}
    for value in args.run:
        label, separator, path = value.partition("=")
        if not separator or not label or (not path):
            raise ValueError(f"Invalid --run value: {value!r}")
        runs[label] = _analyze_run(
            Path(path), samples=int(args.bootstrap_samples), seed=int(args.seed)
        )
    payload = {
        "schema_version": "wm_candidate_selection.causal_guard_analysis.v1",
        "bootstrap_samples": int(args.bootstrap_samples),
        "seed": int(args.seed),
        "delta_definition": "selected_minus_candidate_0; negative_is_better",
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
