# src/data/sampler.py
"""
Sampling helpers for EgoDex windows.

What this file does (in 10 seconds):
- Computes task counts for windows
- Builds a task-balanced WeightedRandomSampler (to mitigate class imbalance)

Copyright (c) 2026 University of Malta
Developed by: RSO I Graham Pellegrini
Project: M.AI.ESTRO
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
from torch.utils.data import WeightedRandomSampler


def compute_task_counts(windows: Sequence[Any]) -> Dict[str, int]:
    """
    Count how many windows belong to each task.

    windows: list of WindowRef-like objects with attribute .task (str)
    """
    return dict(Counter(w.task for w in windows))


def make_task_balanced_sampler(
    windows: Sequence[Any],
    num_samples: Optional[int] = None,
    replacement: bool = True,
    seed: Optional[int] = 0,
) -> Tuple[WeightedRandomSampler, Dict[str, int]]:
    """
    Returns a torch WeightedRandomSampler that approximately equalizes tasks.

    Weight per window = 1 / count(task)
    """
    task_counts = compute_task_counts(windows)
    if len(task_counts) == 0:
        raise ValueError("No tasks found in windows list.")

    weights = torch.tensor(
        [1.0 / float(task_counts[w.task]) for w in windows],
        dtype=torch.double,
    )

    if num_samples is None:
        num_samples = len(windows)

    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=int(num_samples),
        replacement=replacement,
        generator=generator,
    )
    return sampler, task_counts
