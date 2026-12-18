from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from wm_candidate_selection.evaluation.run_io import (
    RunArtifacts,
    load_json_file,
    load_run_artifacts,
)
from wm_candidate_selection.policy.guard.selection_metrics import (
    baseline_selection_rates,
)
from wm_candidate_selection.policy.shared.common import json_ready
from wm_candidate_selection.utils.paths import BenchmarkPaths
from wm_candidate_selection.world_model.evaluation_contract import run_provenance


@dataclass(frozen=True)
class WorkspaceArtifacts:
    export_dir: Path
    export_manifest: dict[str, Any]
    pilot_dir: Path
    pilot_manifest: dict[str, Any]


def write_lewm_candidate_run(
    *,
    split: str,
    baseline: RunArtifacts,
    windows_pkl: Path,
    output_name: str,
    emitted_rows: Sequence[dict[str, Any]],
    candidate_count_rows: Sequence[int],
    selected_counts: Mapping[str, int],
    selection_mode: str = "lewm_best_cost",
    pipeline_name: str = "benchmark LeWM Candidate Replay",
    controller_family: str = "policy_plus_world_model",
    evaluation_mode: str = "lewm_offline_reranking",
    override_margin: float = 0.0,
    runtime_seconds: float = 0.0,
    validation: Mapping[str, Any] | None = None,
    output_root: Path | None = None,
    seed: int | None = None,
) -> Path | None:
    if not emitted_rows:
        return None
    paths = BenchmarkPaths.from_env()
    root = Path(output_root or (paths.runs_root / "egodex" / "policy_guard_lewm_candidate"))
    run_dir = root / str(split) / str(output_name) / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir.mkdir(parents=True, exist_ok=True)

    total = int(len(emitted_rows))
    metrics = {
        "num_windows": total,
        # Counted the literal "act" label, so any frozen diffusion pool reported 0.0.
        **baseline_selection_rates(
            Counter(str(row.get("selected_source", "")) for row in emitted_rows), num_windows=total
        ),
        "selected_immediate_loss_total": float(
            np.mean(
                [float(row["metrics"]["selected_immediate_loss_total"]) for row in emitted_rows]
            )
        ),
        "selected_goal_l2": float(
            np.mean([float(row["metrics"]["selected_goal_l2"]) for row in emitted_rows])
        ),
        "candidate_count_mean": float(np.mean(candidate_count_rows))
        if candidate_count_rows
        else 0.0,
        "candidate_count_max": int(max(candidate_count_rows)) if candidate_count_rows else 0,
        "candidate_count_min": int(min(candidate_count_rows)) if candidate_count_rows else 0,
        "selected_counts": {str(k): int(v) for k, v in selected_counts.items()},
    }
    override_count = int(selected_counts.get("__override__", 0))
    metrics["override_count"] = override_count
    metrics["override_rate"] = float(override_count / max(total, 1))
    metrics["runtime_seconds"] = float(runtime_seconds)
    if validation:
        metrics.update({str(k): json_ready(v) for k, v in validation.items()})

    manifest = {
        "schema_version": "wm_candidate_selection.policy_guard_manifest.v3",
        # This runner produced manifests with no code state, no seed and no support role,
        # so two runs from different working trees were indistinguishable after the fact.
        **run_provenance(
            runner_family="wm_candidate_selection.policy_guard_lewm.planner", seed=seed
        ),
        "pipeline_name": str(pipeline_name),
        "controller_family": str(controller_family),
        "selection_mode": str(selection_mode),
        "evaluation_mode": str(evaluation_mode),
        "candidate_source": "lewm",
        "checkpoint_path": baseline.manifest.get("checkpoint_path"),
        "windows_pkl": str(windows_pkl),
        "split": str(split),
        "action_keys": json_ready(baseline.manifest.get("action_keys", [])),
        "decision_path": str(run_dir / "decisions.jsonl"),
        "metrics_path": str(run_dir / "metrics.json"),
        "selected_counts": {str(k): int(v) for k, v in selected_counts.items()},
        "candidate_count_mean": metrics["candidate_count_mean"],
        "candidate_count_max": metrics["candidate_count_max"],
        "candidate_count_min": metrics["candidate_count_min"],
        "override_count": int(override_count),
        "override_rate": float(metrics["override_rate"]),
        "override_margin": float(override_margin),
        "source_baseline_run_dir": str(baseline.run_dir),
        "runtime_seconds": float(runtime_seconds),
    }
    if validation:
        manifest["validation"] = json_ready(dict(validation))

    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (run_dir / "decisions.jsonl").open("w", encoding="utf-8") as handle:
        for row in emitted_rows:
            handle.write(json.dumps(json_ready(row)) + "\n")
    return run_dir


def latest_run_dir(stage_root: Path) -> Path:
    candidates = [path for path in Path(stage_root).glob("*/*") if path.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No run directories found under: {stage_root}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def resolve_latest_guard_run(split: str) -> Path:
    root = BenchmarkPaths.from_env().runs_root / "egodex" / "policy_guard" / str(split)
    return latest_run_dir(root)


def resolve_latest_lewm_export(split: str) -> Path:
    root = BenchmarkPaths.from_env().runs_root / "egodex" / "lewm_export" / str(split)
    return latest_run_dir(root)


def resolve_latest_lewm_pilot(split: str) -> Path:
    root = BenchmarkPaths.from_env().runs_root / "egodex" / "lewm_train" / str(split)
    return latest_run_dir(root)


def load_guard_run(run_dir: Path) -> RunArtifacts:
    return load_run_artifacts(run_dir, require_decisions=False)


def load_workspace(export_dir: Path, pilot_dir: Path) -> WorkspaceArtifacts:
    export_manifest_path = Path(export_dir) / "manifest.json"
    pilot_manifest_path = Path(pilot_dir) / "manifest.json"
    if not export_manifest_path.exists():
        raise FileNotFoundError(f"Missing LeWM export manifest: {export_manifest_path}")
    if not pilot_manifest_path.exists():
        raise FileNotFoundError(f"Missing LeWM pilot manifest: {pilot_manifest_path}")
    return WorkspaceArtifacts(
        export_dir=Path(export_dir),
        export_manifest=load_json_file(export_manifest_path),
        pilot_dir=Path(pilot_dir),
        pilot_manifest=load_json_file(pilot_manifest_path),
    )
