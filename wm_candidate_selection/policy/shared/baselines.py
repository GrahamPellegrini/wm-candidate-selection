"""Zero-motion and constant-velocity reference policies with pooled seed summaries."""

from __future__ import annotations

import numpy as np
import torch

METRICS = ("translation_l2", "rotation_deg_mean")

POLICIES = ("dp", "act")

SEEDS = (42, 43, 44)

REFERENCE_LABELS = tuple(f"{policy}_seed{seed}" for policy in POLICIES for seed in SEEDS)


def summarize_results(values):
    """Mean errors over windows, then equal-weight mean over all three seeds.

    Compare against that pooled error, never the mean of per-seed percentages.
    Seed 42 ACT is included even though its checkpoint collapsed.
    """
    if set(values) != {"zero_motion", "constant_velocity", *REFERENCE_LABELS}:
        raise ValueError("Supply full-training dp_seed42/43/44 and act_seed42/43/44 references")
    counts = {len(row[metric]) for row in values.values() for metric in METRICS}
    if len(counts) != 1 or 0 in counts:
        raise ValueError("Every reference must have the same nonzero window count")
    results = {
        name: {metric: float(np.mean(samples)) for metric, samples in row.items()}
        for name, row in values.items()
    }
    for policy in POLICIES:
        results[f"{policy}_pooled"] = {
            metric: float(np.mean([results[f"{policy}_seed{seed}"][metric] for seed in SEEDS]))
            for metric in METRICS
        }
    for name in ("zero_motion", "constant_velocity"):
        results[name]["relative_change_pct"] = {
            f"{policy}_pooled": {
                metric: 100
                * (results[name][metric] - results[f"{policy}_pooled"][metric])
                / results[f"{policy}_pooled"][metric]
                for metric in METRICS
            }
            for policy in POLICIES
        }
    return results


def predict_baselines(previous: torch.Tensor, current: torch.Tensor, steps: int):
    """Repeat the last body-frame rigid change: T_next = T_current @ delta.

    Inputs are [K,4,4]. Step one is the first unobserved frame, not current.
    Translation and rotation are coupled by the repeated SE(3) composition.
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    delta = torch.linalg.solve(previous, current)
    pose = current
    extrapolated = []
    for _ in range(steps):
        pose = pose @ delta
        extrapolated.append(pose)
    return {
        "zero_motion": current.unsqueeze(0).repeat(steps, 1, 1, 1),
        "constant_velocity": torch.stack(extrapolated),
    }
