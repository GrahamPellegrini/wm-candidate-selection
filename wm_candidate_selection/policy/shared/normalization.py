from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from wm_candidate_selection.policy.shared.common import json_ready


@dataclass(frozen=True)
class NormalizationStats:
    image_mean: np.ndarray
    image_std: np.ndarray
    state_mean: np.ndarray
    state_std: np.ndarray
    state_min: np.ndarray
    state_max: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray
    action_min: np.ndarray
    action_max: np.ndarray
    sample_count: int

    def to_report(self) -> dict[str, Any]:
        return json_ready(asdict(self))


def mean_std_norm(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / torch.clamp(std, min=1e-6)


def mean_std_denorm(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return x * torch.clamp(std, min=1e-6) + mean


def min_max_norm(x: torch.Tensor, min_val: torch.Tensor, max_val: torch.Tensor) -> torch.Tensor:
    denom = torch.clamp(max_val - min_val, min=1e-6)
    return 2.0 * (x - min_val) / denom - 1.0


def min_max_denorm(x: torch.Tensor, min_val: torch.Tensor, max_val: torch.Tensor) -> torch.Tensor:
    denom = torch.clamp(max_val - min_val, min=1e-6)
    return (x + 1.0) * denom / 2.0 + min_val


def stats_to_device(stats: NormalizationStats, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "image_mean": torch.as_tensor(
            stats.image_mean[:, None, None], dtype=torch.float32, device=device
        ),
        "image_std": torch.as_tensor(
            stats.image_std[:, None, None], dtype=torch.float32, device=device
        ),
        "state_mean": torch.as_tensor(stats.state_mean, dtype=torch.float32, device=device),
        "state_std": torch.as_tensor(stats.state_std, dtype=torch.float32, device=device),
        "state_min": torch.as_tensor(stats.state_min, dtype=torch.float32, device=device),
        "state_max": torch.as_tensor(stats.state_max, dtype=torch.float32, device=device),
        "action_mean": torch.as_tensor(stats.action_mean, dtype=torch.float32, device=device),
        "action_std": torch.as_tensor(stats.action_std, dtype=torch.float32, device=device),
        "action_min": torch.as_tensor(stats.action_min, dtype=torch.float32, device=device),
        "action_max": torch.as_tensor(stats.action_max, dtype=torch.float32, device=device),
    }


def normalization_stats_from_payload(payload: dict[str, Any]) -> NormalizationStats:
    return NormalizationStats(
        image_mean=np.asarray(payload["image_mean"], dtype=np.float32),
        image_std=np.asarray(payload["image_std"], dtype=np.float32),
        state_mean=np.asarray(payload["state_mean"], dtype=np.float32),
        state_std=np.asarray(payload["state_std"], dtype=np.float32),
        state_min=np.asarray(payload["state_min"], dtype=np.float32),
        state_max=np.asarray(payload["state_max"], dtype=np.float32),
        action_mean=np.asarray(payload["action_mean"], dtype=np.float32),
        action_std=np.asarray(payload["action_std"], dtype=np.float32),
        action_min=np.asarray(payload["action_min"], dtype=np.float32),
        action_max=np.asarray(payload["action_max"], dtype=np.float32),
        sample_count=int(payload["sample_count"]),
    )
