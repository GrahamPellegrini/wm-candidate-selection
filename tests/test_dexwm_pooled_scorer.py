from types import SimpleNamespace

import numpy as np
import pytest
from torch import nn

from wm_candidate_selection.world_model.dexwm.pooled_scorer import DexWMPooledScorer


def test_legacy_pool_is_candidate_blind_and_fallback_is_explicit():
    with pytest.raises(RuntimeError, match="not valid for benchmark"):
        DexWMPooledScorer(device="cpu")
    fallback = DexWMPooledScorer(device="cpu", allow_fallback=True)
    model = SimpleNamespace(_loaded=True, _cdit=nn.Identity())
    native = DexWMPooledScorer(model, device="cpu")
    args = dict(
        current_latent=np.array([1.0, 0.0], dtype=np.float32),
        candidates=[("act", None, np.zeros((2, 2))), ("other", None, np.ones((2, 2)))],
        support_latents=np.zeros((1, 2), dtype=np.float32),
        current_state=np.zeros(2),
        current_mask=np.zeros(1),
        goal_latent=None,
        config=SimpleNamespace(support_weight=0.25),
    )
    for scorer in (native, fallback):
        scores = scorer.score_candidates(**args)["scores"]
        np.testing.assert_allclose(scores, [-0.25, -0.25])
    assert "fallback" in fallback.wm_family()
