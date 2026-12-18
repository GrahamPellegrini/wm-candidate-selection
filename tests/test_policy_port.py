"""CPU contracts for the ported runtimes and frozen candidate selection."""

import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from wm_candidate_selection.policy.act.act import ActPolicyRuntime
from wm_candidate_selection.policy.diffusion.diffusion import build_diffusion_runtime
from wm_candidate_selection.policy.guard.guard_runner import run_guard
from wm_candidate_selection.policy.guard.guard_runner_config import GuardRunConfig, WindowContext
from wm_candidate_selection.policy.guard.guard_runner_utils import (
    apply_selection_mode,
    build_decision_line,
    compute_window_metrics,
)
from wm_candidate_selection.policy.shared.constants import (
    ACTION_IS_PAD_KEY,
    ACTION_KEY,
    IMAGE_FEATURE_KEY,
    OBS_STATE_KEY,
)
from wm_candidate_selection.policy.shared.transforms import policy_state_to_tf, tf_to_policy_state
from wm_candidate_selection.protocols import PolicyRuntime


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def observations():
    torch.manual_seed(7)
    batch = {IMAGE_FEATURE_KEY: torch.rand(2, 3, 32, 32), OBS_STATE_KEY: torch.rand(2, 9)}
    stats = {
        "image_mean": torch.zeros(3, 1, 1),
        "image_std": torch.ones(3, 1, 1),
        "state_mean": torch.zeros(9),
        "state_std": torch.ones(9),
        "action_mean": torch.arange(9).float(),
        "action_std": torch.full((9,), 2.0),
    }
    return batch, stats


@pytest.fixture
def diffusion():
    torch.manual_seed(23)
    return build_diffusion_runtime(
        state_dim=9,
        action_dim=9,
        image_size=32,
        pred_len=3,
        device=torch.device("cpu"),
        obs_feat_dim=8,
        d_model=16,
        n_heads=2,
        n_layers=1,
        d_cond=16,
        dropout=0.1,
        num_train_timesteps=8,
        num_inference_steps=2,
        pretrained_backbone=False,
        candidate_noise_seed=123,
    )


def test_diffusion_shape_training_and_padding(diffusion, observations):
    batch, stats = observations
    assert isinstance(diffusion, PolicyRuntime)
    prediction = diffusion.predict_action_chunk(batch, stats=stats, device=torch.device("cpu"))
    assert prediction.shape == (2, 3, 9)
    assert torch.isfinite(prediction).all()
    assert diffusion.obs_encoder.training and diffusion.noise_model.training
    batch[ACTION_KEY] = torch.randn(2, 3, 9)
    batch[ACTION_IS_PAD_KEY] = torch.ones(2, 3, dtype=torch.bool)
    norm = diffusion.normalize_batch(
        batch, stats=stats, device=torch.device("cpu"), include_action=True
    )
    assert diffusion.compute_loss(norm, torch.device("cpu")).item() == 0
    norm[ACTION_IS_PAD_KEY].zero_()
    loss = diffusion.compute_loss(norm, torch.device("cpu"))
    loss.backward()
    assert torch.isfinite(loss) and loss.item() > 0
    assert any(p.grad is not None for p in diffusion.noise_model.parameters())


def test_diffusion_identity_noise_prefix_batch_order_and_seed(diffusion, observations):
    batch, stats = observations
    device = torch.device("cpu")
    keys = [("task/episode/0", i) for i in range(2)]
    noise = diffusion._initial_noise(2, device, noise_keys=keys)
    torch.manual_seed(9876)
    assert torch.equal(noise, diffusion._initial_noise(2, device, noise_keys=keys))
    assert not torch.equal(noise[0], noise[1])
    ids = ["task/episode/0", "task/episode/16"]
    small = diffusion.predict_action_candidates(
        batch, stats=stats, device=device, num_candidates=2, window_ids=ids
    )
    torch.manual_seed(101)
    large = diffusion.predict_action_candidates(
        batch, stats=stats, device=device, num_candidates=4, window_ids=ids
    )
    assert small.shape == (2, 2, 3, 9)
    torch.testing.assert_close(small, large[:2], rtol=0, atol=0)
    reversed_batch = {key: value.flip(0) for key, value in batch.items()}
    reordered = diffusion.predict_action_candidates(
        reversed_batch, stats=stats, device=device, num_candidates=2, window_ids=ids[::-1]
    )
    torch.testing.assert_close(small, reordered.flip(1), atol=1e-5, rtol=1e-5)
    for index in range(2):
        single = {key: value[index : index + 1] for key, value in batch.items()}
        separate = diffusion.predict_action_candidates(
            single, stats=stats, device=device, num_candidates=2, window_ids=[ids[index]]
        )
        torch.testing.assert_close(small[:, index : index + 1], separate, atol=1e-5, rtol=1e-5)
    diffusion.candidate_noise_seed += 1
    assert not torch.equal(noise, diffusion._initial_noise(2, device, noise_keys=keys))
    with pytest.raises(ValueError, match="entries"):
        diffusion._initial_noise(2, device, noise_keys=keys[:1])
    with pytest.raises(ValueError, match="num_candidates"):
        diffusion.predict_action_candidates(batch, stats=stats, device=device, num_candidates=0)


class TinyActBackend(nn.Module):
    """Test double for LeRobot's latent projection, exercising the wrapper's hook."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(latent_dim=2)
        self.model = nn.Module()
        self.model.encoder_latent_input_proj = nn.Linear(2, 9)

    def predict_action_chunk(self, batch):
        count = batch[OBS_STATE_KEY].shape[0]
        latent = self.model.encoder_latent_input_proj(torch.zeros(count, 2))
        return latent[:, None].expand(-1, 3, -1)


def test_act_wrapper_shape_baseline_and_hook_cleanup(observations):
    batch, stats = observations
    policy = TinyActBackend()
    runtime = ActPolicyRuntime(policy, None, 1.0, "test-double", None)
    assert isinstance(runtime, PolicyRuntime)
    kwargs = {"stats": stats, "device": torch.device("cpu")}
    baseline = runtime.predict_action_chunk(batch, **kwargs)
    candidates = runtime.predict_action_candidates(batch, num_candidates=3, **kwargs)
    assert candidates.shape == (3, 2, 3, 9)
    torch.testing.assert_close(baseline, candidates[0])
    assert not torch.equal(candidates[0], candidates[1])
    assert policy.training
    assert not policy.model.encoder_latent_input_proj._forward_pre_hooks


@pytest.mark.parametrize("indices", [(), (1, 1), (-1,), (3,)])
def test_guard_rejects_invalid_eligibility(indices):
    with pytest.raises(ValueError, match="eligible_candidate_indices"):
        apply_selection_mode(
            candidates=[("act", None, np.zeros((3, 9)))] * 3,
            scores=np.array([9, 2, 1]),
            score_data={},
            config=GuardRunConfig(eligible_candidate_indices=indices),
        )


def test_guard_b1_b2_b3_frozen_pool_and_metric_units(tmp_path):
    target = torch.eye(4).repeat(1, 3, 1, 1)
    action = tf_to_policy_state(target)
    action[..., 6] = 3.0
    metrics = compute_window_metrics(
        action[0].numpy(), target[0, :, None].numpy(), ("transforms/rightHand",)
    )
    assert metrics["translation_l2"] == pytest.approx(np.sqrt(3))
    assert metrics["translation_l2_euclidean"] == pytest.approx(3)
    assert "se3_regression_translation_l2" in metrics
    torch.testing.assert_close(policy_state_to_tf(tf_to_policy_state(target)), target)
    pool = [(f"diffusion_transformer_{i}", None, action[0].numpy() + i) for i in range(3)]

    class Scorer:
        def score_candidates(self, **kwargs):
            return {"scores": np.array([10, 2, 3], dtype=np.float32)}

    for mode, eligible, expected in [
        ("policy_only", None, 0),
        ("best_score", None, 0),
        ("world_model_only", (1, 2), 2),
    ]:
        output = tmp_path / mode
        run_guard(
            window_stream=[WindowContext("task/episode/0", {}, pool, None)],
            scorer=Scorer(),
            config=GuardRunConfig(selection_mode=mode, eligible_candidate_indices=eligible),
            output_dir=output,
            action_keys=("transforms/rightHand",),
        )
        row = json.loads((output / "decisions.jsonl").read_text())
        assert row["selected_candidate_index"] == expected
        saved = json.loads((output / "candidates.jsonl").read_text())["candidates"]
        for original, frozen in zip(pool, saved, strict=True):
            np.testing.assert_array_equal(original[2], frozen["chunk"])


def test_all_retained_policy_modules_import():
    from pathlib import Path

    root = Path(__file__).parents[1]
    for path in (root / "wm_candidate_selection/policy").rglob("*.py"):
        module = ".".join(path.relative_to(root).with_suffix("").parts)
        importlib.import_module(module)


@pytest.mark.parametrize(
    "scores, eligible, expected",
    [
        ([99, 2, 1, 3], None, 0),
        ([1, 2, 3, 99], None, 3),
        ([99, 2, 1, 3], (0, 1), 0),
        ([99, 2, 1, 3], (1, 2, 3), 3),
        ([99], None, 0),
    ],
)
def test_b3_preserves_source_eligibility(scores, eligible, expected):
    # Source 8496263 includes candidate 0 by default; exclusion must be explicit.
    pool = [("act", None, np.zeros((3, 9)))] * len(scores)
    config = GuardRunConfig(
        selection_mode="world_model_only", eligible_candidate_indices=eligible
    )
    scores = np.asarray(scores)
    selected, reason = apply_selection_mode(
        candidates=pool, scores=scores, score_data={}, config=config
    )
    assert (selected, reason) == (expected, "world_model_only_best_eligible")
    row = build_decision_line(
        ctx=WindowContext("task/episode/0", {}, pool, None),
        selected_idx=selected,
        override_reason=reason,
        scores=scores,
        score_data={},
        base_metrics={},
        selected_metrics={},
        config=config,
    )
    assert row["selected_candidate_index"] == expected
    assert [item["candidate_index"] for item in row["candidate_decompositions"]] == (
        list(range(len(pool))) if eligible is None else list(eligible)
    )
