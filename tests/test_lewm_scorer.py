from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_lewm_causal_eval import _runtime

from wm_candidate_selection.protocols import WorldModelScorer
from wm_candidate_selection.world_model.lewm.scorer import (
    CausalLewmRolloutScorer,
    LewmRolloutScorer,
)
from wm_candidate_selection.world_model.scorer_base import (
    CAUSAL_ACCESS,
    ORACLE_TERMINAL_ACCESS,
    scorer_information_access,
)


def score(scorer, chunks, goal=None):
    return scorer.score_candidates(
        current_latent=np.zeros(1),
        candidates=[("policy", None, c) for c in chunks],
        support_latents=np.full((1, 1), 999.0),
        current_state=np.zeros(2),
        current_mask=np.ones(2),
        goal_latent=goal,
        config=SimpleNamespace(action_ood_weight=0.0, policy_deviation_weight=0.0),
    )


def context(scorer):
    scorer.prepare_window(
        SimpleNamespace(
            meta={"task": "task", "episode_id": "episode"}, t0=0, obs_len=16, pred_len=16
        )
    )


@pytest.mark.parametrize("count", [1, 3, 7])
def test_causal_adapter_uses_explicit_training_bank_and_flexible_k(count):
    runtime, _, _ = _runtime()
    scorer = CausalLewmRolloutScorer(runtime, support_latents=np.ones((1, 1)))
    context(scorer)
    chunks = [np.arange(1, 17, dtype=np.float32)[:, None].repeat(2, axis=1)]
    chunks += [np.zeros((16, 2), dtype=np.float32) for _ in range(count - 1)]
    result = score(scorer, chunks)
    np.testing.assert_allclose(result["scores"], [0.0] + [-0.25] * (count - 1))
    assert result["scores"].dtype == np.float32
    assert np.argmax(result["scores"]) == 0
    assert isinstance(scorer, WorldModelScorer)
    assert scorer_information_access(scorer) == CAUSAL_ACCESS
    with pytest.raises(ValueError, match="forbids goal_latent"):
        score(scorer, chunks, goal=np.zeros(1))


class CostModel:
    def get_cost(self, info, actions):
        assert "goal" in info
        return actions.square().mean(dim=(-1, -2))


def test_historical_adapter_negates_cost_and_declares_oracle():
    runtime, _, _ = _runtime()
    runtime.model = CostModel()
    # Historical goal scorer intentionally reads the terminal future image.
    runtime.h5file["pixels"] = np.zeros((64, 4, 4, 3), dtype=np.uint8)
    scorer = LewmRolloutScorer(runtime)
    context(scorer)
    result = score(
        scorer, [np.ones((16, 2), dtype=np.float32), np.zeros((16, 2), dtype=np.float32)]
    )
    np.testing.assert_array_equal(result["lewm_costs"], [1.0, 0.0])
    np.testing.assert_array_equal(result["scores"], [-1.0, 0.0])
    assert np.argmax(result["scores"]) == 1
    assert isinstance(scorer, WorldModelScorer)
    assert scorer_information_access(scorer) == ORACLE_TERMINAL_ACCESS
    assert not scorer_information_access(scorer).is_causal
    assert runtime.device == torch.device("cpu")
