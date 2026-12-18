import math

import h5py
import numpy as np
import pytest
import torch

from wm_candidate_selection.data.indexer import WindowRef
from wm_candidate_selection.policy.guard.chunk_metrics import per_sample_chunk_metrics
from wm_candidate_selection.policy.shared.baselines import (
    METRICS,
    REFERENCE_LABELS,
    predict_baselines,
    summarize_results,
)
from wm_candidate_selection.policy.shared.data import (
    IndexedPolicyDataConfig,
    current_state_from_window,
    future_action_chunk_from_window,
)
from wm_candidate_selection.policy.shared.transforms import action_state_to_tf, tf_to_policy_state


def test_constant_rigid_change_and_first_future_step():
    previous = torch.eye(4).repeat(2, 1, 1)
    previous[:, :3, 3] = torch.tensor([2.0, 3.0, 1.0])
    delta = torch.eye(4).repeat(2, 1, 1)
    angle = math.pi / 12
    delta[:, :3, :3] = torch.tensor(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    delta[:, 0, 3] = 0.05
    current = previous @ delta
    result = predict_baselines(previous, current, 16)
    torch.testing.assert_close(result["zero_motion"], current.unsqueeze(0).repeat(16, 1, 1, 1))
    for step in (0, 7, 15):
        expected = previous @ torch.linalg.matrix_power(delta, step + 2)
        torch.testing.assert_close(result["constant_velocity"][step], expected)
    torch.testing.assert_close(result["constant_velocity"][..., :3, :3].det(), torch.ones(16, 2))


def test_loader_boundary_and_canonical_metric(tmp_path):
    # Distinct known motion makes an observation/target off-by-one visible.
    frames = np.tile(np.eye(4, dtype=np.float32), (32, 1, 1))
    frames[:, 0, 3] = np.arange(32) * 0.03
    h5path = tmp_path / "episode.hdf5"
    with h5py.File(h5path, "w") as handle:
        handle.create_dataset("transforms/leftHand", data=frames)
    window = WindowRef("task", "0", 0, 32, h5path, tmp_path / "unused.mp4")
    keys = ("transforms/leftHand",)
    cfg = IndexedPolicyDataConfig(windows_pkl="unused", observation_keys=keys, action_keys=keys)
    from dataclasses import replace

    previous = action_state_to_tf(
        torch.from_numpy(current_state_from_window(window, replace(cfg, obs_len=15))), num_keys=1
    )
    current = action_state_to_tf(
        torch.from_numpy(current_state_from_window(window, cfg)), num_keys=1
    )
    _, target = future_action_chunk_from_window(window, cfg)
    result = predict_baselines(previous, current, 16)
    torch.testing.assert_close(
        result["constant_velocity"], torch.from_numpy(target), atol=2e-6, rtol=2e-6
    )
    chunks = torch.stack([tf_to_policy_state(tf).reshape(16, -1) for tf in result.values()])
    metrics = per_sample_chunk_metrics(chunks, np.stack([target, target]), action_keys=keys)
    assert metrics["translation_l2"][1] < 1e-6
    assert abs(metrics["translation_l2"][0] - 0.03 * 8.5 / math.sqrt(3)) < 1e-6
    assert 0.8 < metrics["rotation_deg_mean"][1] < 0.82


def test_pooled_seed_means_and_percentage_denominator():
    # The collapsed seed must contribute; averaging the ratios gives a different answer.
    values = {
        name: {metric: [error, error + 2] for metric in METRICS}
        for name, error in zip(
            ("zero_motion", "constant_velocity", *REFERENCE_LABELS), (1, 2, 9, 19, 29, 99, 9, 9)
        )
    }
    results = summarize_results(values)
    assert results["dp_pooled"]["translation_l2"] == 20
    assert results["act_pooled"]["translation_l2"] == 40
    assert results["zero_motion"]["relative_change_pct"]["act_pooled"]["translation_l2"] == -95
    assert (
        results["constant_velocity"]["relative_change_pct"]["dp_pooled"]["rotation_deg_mean"] == -85
    )
    del values["act_seed42"]
    with pytest.raises(ValueError, match="full-training"):
        summarize_results(values)


def test_pool_rejects_unequal_window_counts():
    values = {
        name: {metric: [1.0] for metric in METRICS}
        for name in ("zero_motion", "constant_velocity", *REFERENCE_LABELS)
    }
    values["act_seed44"]["translation_l2"].append(2.0)
    with pytest.raises(ValueError, match="window count"):
        summarize_results(values)
