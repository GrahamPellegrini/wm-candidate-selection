import numpy as np
import pytest
from test_vjepa2_scoring import SyntheticAdapter, inputs

from wm_candidate_selection.policy.guard.guard_runner_config import GuardRunConfig
from wm_candidate_selection.world_model.vjepa2_no_ac.scorer import Vjepa2NoAcScorer


@pytest.mark.parametrize("steps", [1, 3])
def test_action_blind_scores_tie_and_ignore_actions(steps):
    adapter = SyntheticAdapter()
    model = Vjepa2NoAcScorer(adapter=adapter)
    config = GuardRunConfig(rollout_steps=steps, uncertainty_weight=2)
    kwargs = inputs()
    scores = model.score_candidates(**kwargs, config=config)["scores"]
    np.testing.assert_allclose(scores, [-0.4, -0.4])
    assert np.argmax(scores) == 0
    assert len(adapter.calls) == steps
    for call in adapter.calls:
        np.testing.assert_array_equal(call["action_delta"], np.zeros((2, 18)))
        np.testing.assert_array_equal(call["mask_vec"], [[1, 0, 0], [1, 0, 0]])
    kwargs["candidates"][1][2][:] = 1000
    np.testing.assert_array_equal(model.score_candidates(**kwargs, config=config)["scores"], scores)
    assert model.information_access().goal_conditional
