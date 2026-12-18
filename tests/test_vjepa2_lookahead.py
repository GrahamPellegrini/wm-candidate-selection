import numpy as np
import pytest
from test_vjepa2_scoring import SyntheticAdapter, inputs, scorer

from wm_candidate_selection.policy.guard.guard_runner_config import GuardRunConfig
from wm_candidate_selection.world_model.vjepa2_ac.action_repr import ActionConditioningSpec
from wm_candidate_selection.world_model.vjepa2_ac.guard_utils import score_candidate_pool


@pytest.mark.parametrize("steps", [1, 3])
def test_lookahead_matches_action_head_except_rms_penalty(steps):
    kwargs = inputs()
    kwargs["current_mask"] = np.zeros(3, dtype=np.float32)
    kwargs["candidates"][1][2][:, :9] = 2
    config = GuardRunConfig(
        rollout_steps=steps,
        rollout_discount=0.5,
        term_calibration={"support_penalty": {"mean": 0.1, "std": 2}},
    )
    adapter = SyntheticAdapter()
    actual = score_candidate_pool(
        **kwargs,
        summary_mean=np.zeros(18),
        summary_std=np.ones(18),
        adapter=adapter,
        action_spec=ActionConditioningSpec(),
        resolved=config,
    )
    generic = scorer(SyntheticAdapter()).score_candidates(**kwargs, config=config)
    for key in ["progress", "goal_dists", "support_penalty", "uncertainty_penalty", "policy_dev"]:
        np.testing.assert_allclose(actual[key], generic[key], atol=1e-6)
    np.testing.assert_allclose(actual["action_penalty"], [0, np.sqrt(2.5)])
    np.testing.assert_allclose(generic["action_penalty"], [0, 1.5])
    np.testing.assert_allclose(
        actual["scores"],
        generic["scores"] - 0.1 * (actual["action_penalty"] - generic["action_penalty"]),
        atol=1e-6,
    )
    assert np.argmax(actual["scores"]) == np.argmax(generic["scores"])
