"""Numerical convergence curves without plotting or external paper heuristics."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from wm_candidate_selection.convergence.result_schema import validate_result_payload


@dataclass(frozen=True)
class ConvergencePoint:
    sample_size: int
    sample_name: str
    final_loss: float
    best_loss: float
    num_epochs: int
    data_unit: str
    metric_name: str
    actual_train_items: int | None = None


def load_convergence_results(model_type: str, convergence_root: Path) -> list[ConvergencePoint]:
    """Read v3 result.json cells and preserve planned versus actual exposure."""
    points = []
    for path in sorted((Path(convergence_root) / model_type).glob("*/result.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        errors = validate_result_payload(data)
        if errors:
            raise ValueError(f"Invalid convergence result {path}: {errors}")
        if data["status"] != "completed" or data["metric_type"] != "loss":
            continue
        if data["model_type"] != model_type:
            raise ValueError(f"Model mismatch in {path}")
        metrics = data["metrics"]
        points.append(
            ConvergencePoint(
                sample_size=data["effective_train_items"],
                sample_name=data["sample_size"],
                final_loss=metrics["final_loss"],
                best_loss=metrics["final_loss"],
                num_epochs=metrics.get("epochs_completed", 1),
                data_unit=data["data_unit"],
                metric_name=data["metric_name"],
                actual_train_items=data.get("actual_train_items"),
            )
        )
    if len({(p.data_unit, p.metric_name) for p in points}) > 1:
        raise ValueError("Cannot compare convergence cells with different units or metrics")
    return sorted(points, key=lambda point: point.sample_size)


def find_elbow_point(points: list[ConvergencePoint], threshold: float = 0.05) -> tuple[int, float]:
    """First adjacent loss improvement below threshold; descriptive, not a proof.

    This retains the source study's heuristic. Loss increases also satisfy the
    rule; callers should inspect the full curve before choosing an exposure.
    """
    if not points or not 0 <= threshold < 1:
        raise ValueError("Need nonempty points and threshold in [0, 1)")
    for previous, current in zip(points, points[1:]):
        improvement = (
            (previous.best_loss - current.best_loss) / previous.best_loss
            if previous.best_loss > 0
            else 0
        )
        if improvement < threshold:
            return current.sample_size, current.best_loss
    return points[-1].sample_size, points[-1].best_loss
