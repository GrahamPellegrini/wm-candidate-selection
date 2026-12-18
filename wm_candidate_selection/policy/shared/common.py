from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Sequence, TypeVar

import numpy as np
import torch
import torch.nn as nn

from wm_candidate_selection.policy.shared.constants import (
    ACTION_KEY,
    IMAGE_FEATURE_KEY,
    OBS_STATE_KEY,
)

T = TypeVar("T")


def parse_csv(raw: str | None, *, default: Sequence[str]) -> tuple[str, ...]:
    if raw is None:
        return tuple(default)
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return tuple(items) if items else tuple(default)


def json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_ready(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def load_ordered_ids(path: str | Path | None) -> list[str]:
    if path is None:
        return []
    return [
        line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def apply_index_selection(
    items: Sequence[T],
    *,
    limit_windows: int | None = None,
    single_window_index: int | None = None,
    item_label: str = "item",
) -> list[T]:
    selected = list(items)
    if limit_windows is not None:
        selected = selected[: int(limit_windows)]
    if single_window_index is not None:
        idx = int(single_window_index)
        if idx < 0 or idx >= len(selected):
            raise IndexError(f"{item_label}_index out of range: {idx}")
        selected = [selected[idx]]
    return selected


def resolve_ordered_window_ids(
    *,
    requested_ids: Sequence[str] | None,
    primary_ids: Sequence[str],
    secondary_ids: Sequence[str] | None = None,
    limit_windows: int | None = None,
    single_window_index: int | None = None,
    item_label: str = "single_window",
    missing_context: str = "requested windows",
) -> list[str]:
    primary = [str(item) for item in primary_ids]
    secondary = None if secondary_ids is None else {str(item) for item in secondary_ids}
    requested = None if requested_ids is None else [str(item) for item in requested_ids]

    if requested is not None:
        primary_set = set(primary)
        missing = [
            window_id
            for window_id in requested
            if window_id not in primary_set
            or (secondary is not None and window_id not in secondary)
        ]
        if missing:
            preview = ", ".join(missing[:5])
            suffix = " ..." if len(missing) > 5 else ""
            raise KeyError(f"{len(missing)} {missing_context} were missing: {preview}{suffix}")
        selected = requested
    elif secondary is None:
        selected = primary
    else:
        selected = sorted(set(primary) & secondary)

    return apply_index_selection(
        selected,
        limit_windows=limit_windows,
        single_window_index=single_window_index,
        item_label=item_label,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def bytes_to_mib(num_bytes: float) -> float:
    return float(num_bytes) / (1024.0 * 1024.0)


def parameter_mib(model: nn.Module) -> float:
    total = 0
    for p in model.parameters():
        total += p.numel() * p.element_size()
    return bytes_to_mib(total)


def batch_stats(batch: dict[str, Any]) -> dict[str, Any]:
    stats: dict[str, Any] = {
        IMAGE_FEATURE_KEY: list(batch[IMAGE_FEATURE_KEY].shape),
        OBS_STATE_KEY: list(batch[OBS_STATE_KEY].shape),
        ACTION_KEY: list(batch[ACTION_KEY].shape),
        "image_dtype": str(batch[IMAGE_FEATURE_KEY].dtype),
        "state_dtype": str(batch[OBS_STATE_KEY].dtype),
        "action_dtype": str(batch[ACTION_KEY].dtype),
    }
    if "meta" in batch and batch["meta"]:
        stats["meta_example"] = dict(batch["meta"][0])
    return stats


def preview_task_counts(
    task_counts: dict[str, int] | None, *, limit: int = 10
) -> list[dict[str, Any]]:
    if not task_counts:
        return []
    return [
        {"task": task, "samples": int(count)}
        for task, count in sorted(task_counts.items(), key=lambda item: (-item[1], item[0]))[:limit]
    ]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
