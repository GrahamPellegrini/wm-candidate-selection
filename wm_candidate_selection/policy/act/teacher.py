from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TeacherFilterConfig:
    decisions_path: Path
    mix_ratio: float = 0.5
    override_margin: float = 0.0
    uncertainty_threshold: float | None = None
    require_immediate_non_worse: bool = True
    comparison_csv: Path | None = None
    require_shape_non_worse: bool = False
    seed: int = 42

    def validate(self) -> None:
        if not (0.0 <= float(self.mix_ratio) <= 1.0):
            raise ValueError(f"teacher mix_ratio must be in [0,1], got {self.mix_ratio}")


def _bucket(window_id: str, *, seed: int) -> float:
    digest = hashlib.sha1(f"{int(seed)}:{window_id}".encode("utf-8")).hexdigest()
    return float(int(digest[:8], 16)) / float(0xFFFFFFFF)


def _load_comparison_rows(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    rows: dict[str, dict[str, str]] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            window_id = str(row.get("window_id", "")).strip()
            if window_id:
                rows[window_id] = dict(row)
    return rows


def _passes_shape_filter(row: dict[str, str]) -> bool:
    metric_names = (
        "velocity_l2",
        "acceleration_l2",
        "straightness_error",
        "path_length_error",
        "turning_point_error",
    )
    for metric in metric_names:
        selected_key = f"candidate_selected_{metric}"
        act_key = f"candidate_act_{metric}"
        if selected_key not in row or act_key not in row:
            return False
        if float(row[selected_key]) > float(row[act_key]):
            return False
    return True


def _passes_teacher_filter(
    payload: dict[str, Any],
    *,
    config: TeacherFilterConfig,
    comparison_row: dict[str, str] | None,
) -> bool:
    selected_source = str(payload.get("selected_source", ""))
    if selected_source == "act":
        return False
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        return False
    selected_score = float(metrics.get("selected_score", 0.0))
    act_score = float(metrics.get("act_score", 0.0))
    if (selected_score - act_score) < float(config.override_margin):
        return False
    if float(metrics.get("selected_goal_l2", np.inf)) >= float(metrics.get("act_goal_l2", np.inf)):
        return False
    if bool(config.require_immediate_non_worse):
        if float(metrics.get("selected_immediate_loss_total", np.inf)) > float(
            metrics.get("act_immediate_loss_total", np.inf)
        ):
            return False
    uncertainty_threshold = config.uncertainty_threshold
    if uncertainty_threshold is not None:
        selected_unc = metrics.get("selected_transition_uncertainty")
        if selected_unc is not None and float(selected_unc) > float(uncertainty_threshold):
            return False
    if bool(config.require_shape_non_worse):
        if comparison_row is None or not _passes_shape_filter(comparison_row):
            return False
    return True


def load_teacher_action_map(
    config: TeacherFilterConfig,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    config.validate()
    selected: dict[str, np.ndarray] = {}
    comparison_rows = _load_comparison_rows(config.comparison_csv)
    total_rows = 0
    eligible_rows = 0
    mixed_rows = 0
    with Path(config.decisions_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            total_rows += 1
            payload = json.loads(line)
            window_id = str(payload.get("window_id", "")).strip()
            comparison_row = comparison_rows.get(window_id) if window_id else None
            if not _passes_teacher_filter(payload, config=config, comparison_row=comparison_row):
                continue
            eligible_rows += 1
            if not window_id:
                continue
            if _bucket(window_id, seed=int(config.seed)) > float(config.mix_ratio):
                continue
            action_chunk = np.asarray(payload.get("selected_action_chunk"), dtype=np.float32)
            if action_chunk.ndim != 2:
                continue
            selected[window_id] = action_chunk.astype(np.float32, copy=True)
            mixed_rows += 1
    summary = {
        "decisions_path": str(config.decisions_path),
        "mix_ratio": float(config.mix_ratio),
        "override_margin": float(config.override_margin),
        "uncertainty_threshold": (
            None if config.uncertainty_threshold is None else float(config.uncertainty_threshold)
        ),
        "require_immediate_non_worse": bool(config.require_immediate_non_worse),
        "comparison_csv": (None if config.comparison_csv is None else str(config.comparison_csv)),
        "require_shape_non_worse": bool(config.require_shape_non_worse),
        "seed": int(config.seed),
        "total_rows": int(total_rows),
        "eligible_rows": int(eligible_rows),
        "mixed_rows": int(mixed_rows),
    }
    return selected, summary
