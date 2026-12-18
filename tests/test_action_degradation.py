import numpy as np
import pytest
from test_vjepa2_scoring import SyntheticAdapter, inputs

from wm_candidate_selection.policy.guard.guard_runner_config import GuardRunConfig
from wm_candidate_selection.world_model.pointworld.action_adapter import HandToArmActionAdapter
from wm_candidate_selection.world_model.pointworld.scorer import ActionDegradationScorer


def test_exact_projection_coordinates():
    actions = np.arange(36, dtype=np.float32).reshape(1, 2, 18)
    result = HandToArmActionAdapter().adapt(actions)
    np.testing.assert_array_equal(result[:, :, :6], actions[:, :, :6])
    np.testing.assert_array_equal(result[:, :, 6], actions[:, :, 6:].mean(axis=2))
    with pytest.raises(ValueError, match="action dims"):
        HandToArmActionAdapter().adapt(np.zeros((1, 2, 7)))


@pytest.mark.parametrize("steps", [1, 3])
def test_degraded_actions_zero_padding_state_subtraction_and_argmax(steps):
    adapter = SyntheticAdapter()
    model = ActionDegradationScorer(adapter=adapter, action_adapter=HandToArmActionAdapter())
    kwargs = inputs()
    kwargs["current_state"][:] = 0.25
    result = model.score_candidates(
        **kwargs, config=GuardRunConfig(rollout_steps=steps, support_weight=0, uncertainty_weight=0)
    )
    assert np.argmax(result["scores"]) == 1
    assert model.wm_family() == "pointworld_proxy"
    expected = np.zeros((2, 18), dtype=np.float32)
    expected[1, :7] = 1
    expected -= 0.25
    for call in adapter.calls:
        np.testing.assert_array_equal(call["action_delta"], expected)
    assert len(adapter.calls) == steps
    assert model.information_access().goal_conditional
