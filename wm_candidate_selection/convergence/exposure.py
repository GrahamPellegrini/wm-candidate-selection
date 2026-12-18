"""Exposure planning for EgoDex convergence and fair retraining.

The v3 study treats fairness as global data exposure, not local DataLoader
batches or wall-clock time.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from wm_candidate_selection.utils.paths import BenchmarkPaths


def _study_config() -> dict[str, Any]:
    import yaml

    config = BenchmarkPaths.from_env().project_root / "config" / "benchmark.yaml"
    with config.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)["convergence"]


def get_model_config(model_type: str) -> SimpleNamespace:
    try:
        cfg = dict(_study_config()["models"][model_type])
    except KeyError as exc:
        raise ValueError(f"Unknown model: {model_type}") from exc
    cfg["global_batch_size"] = cfg["batch_size"] * cfg["world_size"] * cfg["grad_accumulation"]
    return SimpleNamespace(**cfg)


def get_num_samples(sample_size: str) -> int | float:
    try:
        size = _study_config()["sizes"][sample_size]
    except KeyError as exc:
        raise ValueError(f"Unknown size: {sample_size}") from exc
    return float("inf") if size is None else int(size)


def get_sample_names() -> list[str]:
    return list(_study_config()["sizes"])


@dataclass(frozen=True)
class ExposurePlan:
    schema_version: str
    study_id: str
    model_type: str
    sample_size: str
    sample_budget: int | None
    data_unit: str
    per_device_batch_size: int
    world_size: int
    grad_accumulation: int
    global_batch_size: int
    optimizer_steps_requested: int | None
    effective_train_items: int | None
    train_items_available: int | None
    split_scope: str


def plan_exposure(
    *,
    model_type: str,
    sample_size: str,
    study_id: str = "egodex_1_v3",
    train_items_available: int | None = None,
    split_scope: str = "egodex_parts_1_2_3_stratified",
) -> ExposurePlan:
    cfg = get_model_config(model_type)
    overrides = _study_config()["models"][model_type].get("world_size_by_size", {})
    cfg.world_size = int(overrides.get(sample_size, cfg.world_size))
    cfg.global_batch_size = cfg.batch_size * cfg.world_size * cfg.grad_accumulation
    try:
        raw_budget = get_num_samples(sample_size)
    except ValueError:
        raw_budget = int(sample_size)
    sample_budget = None if raw_budget == float("inf") else int(raw_budget)
    budget_for_steps = train_items_available if sample_budget is None else sample_budget

    optimizer_steps = None
    effective = None
    if budget_for_steps is not None:
        optimizer_steps = max(1, int(budget_for_steps) // int(cfg.global_batch_size))
        effective = int(optimizer_steps) * int(cfg.global_batch_size)

    return ExposurePlan(
        schema_version="wm_candidate_selection.exposure_plan.v1",
        study_id=str(study_id),
        model_type=str(model_type),
        sample_size=str(sample_size),
        sample_budget=sample_budget,
        data_unit=str(cfg.data_unit),
        per_device_batch_size=int(cfg.batch_size),
        world_size=int(cfg.world_size),
        grad_accumulation=int(cfg.grad_accumulation),
        global_batch_size=int(cfg.global_batch_size),
        optimizer_steps_requested=optimizer_steps,
        effective_train_items=effective,
        train_items_available=None if train_items_available is None else int(train_items_available),
        split_scope=str(split_scope),
    )


def result_exposure_fields(
    plan: ExposurePlan, *, optimizer_steps_completed: int | None = None
) -> dict[str, Any]:
    completed = (
        plan.optimizer_steps_requested
        if optimizer_steps_completed is None
        else int(optimizer_steps_completed)
    )
    effective_completed = None
    if completed is not None:
        effective_completed = int(completed) * int(plan.global_batch_size)
    payload = asdict(plan)
    payload["optimizer_steps_completed"] = completed
    payload["effective_train_items_completed"] = effective_completed
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print EgoDex v3 exposure plans")
    parser.add_argument(
        "--model", dest="models", action="append", help="Model to plan; repeat or omit for all"
    )
    parser.add_argument(
        "--size", dest="sizes", action="append", help="Sample size to plan; repeat or omit for all"
    )
    parser.add_argument("--study-id", default="egodex_1_v3")
    parser.add_argument("--train-items-available", type=int, default=None)
    parser.add_argument("--split-scope", default="egodex_parts_1_2_3_stratified")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    models = args.models or [
        "act",
        "diffusion",
        "vjepa2_ac",
        "vjepa2_no_ac",
        "dexwm",
        "lewm",
        "action_degradation",
    ]
    sizes = args.sizes or [size for size in get_sample_names() if size != "all"]
    rows = [
        asdict(
            plan_exposure(
                model_type=model,
                sample_size=size,
                study_id=str(args.study_id),
                train_items_available=args.train_items_available,
                split_scope=str(args.split_scope),
            )
        )
        for model in models
        for size in sizes
    ]
    text = json.dumps(rows, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
