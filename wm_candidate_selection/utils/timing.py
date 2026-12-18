from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

try:
    import torch

    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


def _gpu_available() -> bool:
    return _TORCH_AVAILABLE and torch.cuda.is_available()


def _reset_peak_memory() -> None:
    if _gpu_available():
        torch.cuda.reset_peak_memory_stats()


def _peak_memory_mb() -> float | None:
    if _gpu_available():
        return float(torch.cuda.max_memory_allocated()) / (1024**2)
    return None


@dataclass
class StageTimer:
    """Wall-clock + optional GPU peak memory timer for a named pipeline stage."""

    label: str
    _start: float = field(default_factory=time.perf_counter, init=False, repr=False)
    _track_gpu: bool = field(default=False, init=False, repr=False)

    def start_gpu_tracking(self) -> None:
        _reset_peak_memory()
        self._track_gpu = True

    def elapsed_seconds(self) -> float:
        return time.perf_counter() - self._start

    def gpu_peak_mb(self) -> float | None:
        if not self._track_gpu:
            return None
        return _peak_memory_mb()

    def summary(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            f"{self.label}_elapsed_seconds": round(self.elapsed_seconds(), 3),
        }
        peak = self.gpu_peak_mb()
        if peak is not None:
            d[f"{self.label}_gpu_peak_memory_mb"] = round(peak, 1)
        return d


@dataclass
class WindowTimer:
    """Per-window timing breakdown: policy inference vs world-model scoring."""

    _policy_start: float | None = field(default=None, init=False, repr=False)
    _policy_end: float | None = field(default=None, init=False, repr=False)
    _scoring_start: float | None = field(default=None, init=False, repr=False)
    _scoring_end: float | None = field(default=None, init=False, repr=False)

    def start_policy(self) -> None:
        self._policy_start = time.perf_counter()

    def end_policy(self) -> None:
        self._policy_end = time.perf_counter()

    def start_scoring(self) -> None:
        self._scoring_start = time.perf_counter()

    def end_scoring(self) -> None:
        self._scoring_end = time.perf_counter()

    def policy_ms(self) -> float | None:
        if self._policy_start is not None and self._policy_end is not None:
            return round((self._policy_end - self._policy_start) * 1000, 3)
        return None

    def scoring_ms(self) -> float | None:
        if self._scoring_start is not None and self._scoring_end is not None:
            return round((self._scoring_end - self._scoring_start) * 1000, 3)
        return None

    def total_ms(self) -> float | None:
        p = self.policy_ms()
        s = self.scoring_ms()
        if p is not None and s is not None:
            return round(p + s, 3)
        return p or s

    def to_dict(self) -> dict[str, float]:
        d: dict[str, float] = {}
        p = self.policy_ms()
        if p is not None:
            d["policy_inference_ms"] = p
        s = self.scoring_ms()
        if s is not None:
            d["scoring_ms"] = s
        t = self.total_ms()
        if t is not None:
            d["total_ms"] = t
        return d


def aggregate_window_timings(rows: list[dict[str, float]]) -> dict[str, float]:
    """Compute mean/p50/p95 for each timing field across a list of window timing dicts."""
    if not rows:
        return {}
    import numpy as np

    keys = [k for k in rows[0] if k in {"policy_inference_ms", "scoring_ms", "total_ms"}]
    result: dict[str, float] = {}
    for key in keys:
        vals = [float(r[key]) for r in rows if key in r]
        if not vals:
            continue
        arr = np.array(vals)
        result[f"{key}_mean"] = round(float(arr.mean()), 3)
        result[f"{key}_p50"] = round(float(np.percentile(arr, 50)), 3)
        result[f"{key}_p95"] = round(float(np.percentile(arr, 95)), 3)
    return result
