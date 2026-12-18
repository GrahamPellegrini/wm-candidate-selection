from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_checkpoint(checkpoint_path: Path) -> tuple[set[str], dict[str, Any]]:
    done: set[str] = set()
    acc: dict[str, Any] = {
        "act_costs": [],
        "selected_costs": [],
        "best_costs": [],
        "wins": 0,
        "lewm_margin_over_baseline": [],
        "choice_non_act": 0,
        "choice_matches_baseline": 0,
        "choice_beats_act": 0,
        "chosen_override_count": 0,
        "lewm_candidate_count_rows": [],
        "lewm_selected_counts": {},
        "lewm_metric_rows": [],
        "act_metric_rows": [],
        "baseline_metric_rows": [],
        "emitted_candidate_rows": [],
        "lewm_choice_rows": [],
        "lewm_cost_rows": [],
    }
    if not checkpoint_path.exists():
        return done, acc
    with checkpoint_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            window_id = rec.get("window_id")
            if not window_id:
                continue
            done.add(str(window_id))
            acc["act_costs"].append(float(rec["act_cost"]))
            acc["selected_costs"].append(float(rec["selected_cost"]))
            acc["wins"] += int(rec.get("wins", 0))
            if rec.get("cost_row"):
                acc["lewm_cost_rows"].append(rec["cost_row"])
            if rec.get("candidate_count") is not None:
                acc["lewm_candidate_count_rows"].append(int(rec["candidate_count"]))
                acc["best_costs"].append(float(rec["best_cost"]))
                acc["lewm_margin_over_baseline"].append(float(rec["margin_over_baseline"]))
                acc["choice_non_act"] += int(rec.get("choice_non_act", 0))
                acc["choice_matches_baseline"] += int(rec.get("choice_matches_baseline", 0))
                acc["choice_beats_act"] += int(rec.get("choice_beats_act", 0))
                acc["chosen_override_count"] += int(rec.get("chosen_override", 0))
                chosen_source = rec.get("chosen_source_str", "")
                if chosen_source:
                    acc["lewm_selected_counts"][chosen_source] = (
                        acc["lewm_selected_counts"].get(chosen_source, 0) + 1
                    )
                    if rec.get("chosen_override"):
                        acc["lewm_selected_counts"]["__override__"] = (
                            acc["lewm_selected_counts"].get("__override__", 0) + 1
                        )
                if rec.get("choice_row"):
                    acc["lewm_choice_rows"].append(rec["choice_row"])
                if rec.get("emitted_row"):
                    acc["emitted_candidate_rows"].append(rec["emitted_row"])
                if rec.get("lewm_metric") is not None:
                    acc["lewm_metric_rows"].append(rec["lewm_metric"])
                    acc["act_metric_rows"].append(rec["act_metric"])
                    acc["baseline_metric_rows"].append(rec["base_metric"])
    return done, acc


def checkpoint_record(
    window_id: str,
    *,
    act_cost: float,
    selected_cost: float,
    cost_row: dict[str, Any] | None,
    candidate_count: int | None,
    best_cost: float | None,
    margin_over_baseline: float | None,
    chosen_source: str | None,
    reference_source: str | None,
    chosen_cost: float | None,
    use_lewm_override: bool | None,
    chosen_metrics: dict[str, Any] | None,
    act_metrics: dict[str, Any] | None,
    baseline_metrics: dict[str, Any] | None,
    has_window: bool,
    choice_row: dict[str, Any] | None,
    emitted_row: dict[str, Any] | None,
) -> str:
    rec: dict[str, Any] = {
        "window_id": window_id,
        "act_cost": float(act_cost),
        "selected_cost": float(selected_cost),
        "wins": int(selected_cost < act_cost),
    }
    if cost_row is not None:
        rec["cost_row"] = cost_row
    if candidate_count is not None:
        rec["candidate_count"] = int(candidate_count)
        rec["best_cost"] = float(best_cost)
        rec["margin_over_baseline"] = float(margin_over_baseline)
        rec["chosen_source_str"] = str(chosen_source)
        rec["choice_non_act"] = int(str(chosen_source) != "act")
        rec["choice_matches_baseline"] = int(str(chosen_source) == str(reference_source))
        rec["choice_beats_act"] = int(float(chosen_cost) < float(act_cost))
        rec["chosen_override"] = int(bool(use_lewm_override))
        if choice_row is not None:
            rec["choice_row"] = choice_row
        if emitted_row is not None:
            rec["emitted_row"] = emitted_row
        if has_window and chosen_metrics is not None:
            rec["lewm_metric"] = {
                "translation_l2": float(chosen_metrics.get("translation_l2", float("nan"))),
                "rotation_deg_mean": float(chosen_metrics.get("rotation_deg_mean", float("nan"))),
            }
            rec["act_metric"] = {
                "translation_l2": float(act_metrics.get("translation_l2", float("nan"))),
                "rotation_deg_mean": float(act_metrics.get("rotation_deg_mean", float("nan"))),
            }
            rec["base_metric"] = {
                "translation_l2": float(baseline_metrics.get("translation_l2", float("nan"))),
                "rotation_deg_mean": float(baseline_metrics.get("rotation_deg_mean", float("nan"))),
            }
    return json.dumps(rec, allow_nan=True)
