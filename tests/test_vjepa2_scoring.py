from types import SimpleNamespace

import numpy as np
import pytest

from wm_candidate_selection.policy.guard.guard_runner_config import GuardRunConfig
from wm_candidate_selection.world_model.scorer_base import effective_information_access
from wm_candidate_selection.world_model.vjepa2_ac.action_repr import ActionConditioningSpec
from wm_candidate_selection.world_model.vjepa2_ac.scorer import Vjepa2ActionHeadScorer


class SyntheticAdapter:
    config = SimpleNamespace(action_dim=18, mask_dim=3)

    def __init__(self):
        self.calls = []

    def predict_next_latent_batch_with_uncertainty(self, **kwargs):
        self.calls.append(kwargs)
        z = kwargs["latent_t"] + kwargs["action_delta"][:, :2]
        return z, np.full(len(z), 0.2, dtype=np.float32)


def inputs():
    chunks = [np.zeros((2, 18), dtype=np.float32), np.ones((2, 18), dtype=np.float32)]
    return dict(
        current_latent=np.zeros(2, dtype=np.float32),
        candidates=[("policy", None, chunks[0]), ("alternative", None, chunks[1])],
        support_latents=np.zeros((1, 2), dtype=np.float32),
        current_state=np.zeros(18, dtype=np.float32),
        current_mask=np.array([1.0]),
        goal_latent=np.array([3.0, 3.0], dtype=np.float32),
    )


def scorer(adapter):
    return Vjepa2ActionHeadScorer(
        adapter=adapter,
        action_spec=ActionConditioningSpec(),
        summary_mean=np.zeros(18),
        summary_std=np.ones(18),
    )


@pytest.mark.parametrize("steps", [1, 3])
def test_action_head_progress_rollout_and_argmax(steps):
    adapter = SyntheticAdapter()
    model = scorer(adapter)
    result = model.score_candidates(
        **inputs(),
        config=GuardRunConfig(
            rollout_steps=steps, support_weight=0, action_ood_weight=0, policy_deviation_weight=0
        ),
    )
    assert np.argmax(result["scores"]) == 1
    np.testing.assert_allclose(result["progress"], [0, steps * np.sqrt(2)], rtol=1e-6)
    assert len(adapter.calls) == steps
    np.testing.assert_array_equal(adapter.calls[0]["mask_vec"], [[1, 0, 0], [1, 0, 0]])
    assert len(model.get_term_accumulator()["progress"]) == 2
    assert effective_information_access(
        model.information_access(), goal_supplied=True
    ).uses_future_frames


def test_no_goal_penalty_sign_and_calibration():
    kwargs = inputs()
    kwargs["goal_latent"] = None
    result = scorer(SyntheticAdapter()).score_candidates(
        **kwargs,
        config=GuardRunConfig(
            support_weight=1, action_ood_weight=1, policy_deviation_weight=1, uncertainty_weight=1
        ),
    )
    np.testing.assert_allclose(result["scores"], [-0.2, -np.sqrt(2) - 2.2], rtol=1e-6)
    assert np.argmax(result["scores"]) == 0
    assert result["scores"].dtype == np.float32
