"""Validation for exposure-calibrated convergence result JSON."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = {
    "schema_version",
    "study_id",
    "status",
    "model_type",
    "sample_size",
    "data_unit",
    "per_device_batch_size",
    "world_size",
    "grad_accumulation",
    "global_batch_size",
    "optimizer_steps_requested",
    "effective_train_items",
    "metric_type",
    "metric_name",
    "metric_source",
}


def validate_result_payload(payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    missing = sorted(field for field in REQUIRED_FIELDS if field not in payload)
    if missing:
        errors.append(f"missing required fields: {', '.join(missing)}")
    integers = {}
    for field in (
        "per_device_batch_size",
        "world_size",
        "grad_accumulation",
        "global_batch_size",
        "optimizer_steps_requested",
        "effective_train_items",
    ):
        value = payload.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            errors.append(f"{field} must be a positive integer")
        else:
            integers[field] = value
    factors = ("per_device_batch_size", "world_size", "grad_accumulation")
    if all(key in integers for key in (*factors, "global_batch_size")):
        if integers["global_batch_size"] != math.prod(integers[key] for key in factors):
            errors.append("global_batch_size does not match batch * world size * accumulation")
    if all(
        key in integers
        for key in ("global_batch_size", "optimizer_steps_requested", "effective_train_items")
    ):
        expected = integers["global_batch_size"] * integers["optimizer_steps_requested"]
        if integers["effective_train_items"] != expected:
            errors.append("effective_train_items does not match planned batch * steps")
    if payload.get("status") == "completed" and payload.get("metric_type") == "loss":
        metrics = payload.get("metrics")
        loss = metrics.get("final_loss") if isinstance(metrics, dict) else None
        if not isinstance(loss, (int, float)) or isinstance(loss, bool) or not math.isfinite(loss):
            errors.append("completed loss result must include finite metrics.final_loss")
    return errors


def validate_result_file(path: Path) -> list[str]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"failed to parse JSON: {exc}"]
    if not isinstance(payload, dict):
        return ["result JSON must contain an object"]
    return validate_result_payload(payload)


def _main() -> int:
    parser = argparse.ArgumentParser(description="Validate EgoDex convergence result JSON files")
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    failed = False
    for path in args.paths:
        errors = validate_result_file(path)
        if errors:
            failed = True
            print(f"{path}: invalid")
            for error in errors:
                print(f"  - {error}")
        else:
            print(f"{path}: ok")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_main())
