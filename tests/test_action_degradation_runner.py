from types import SimpleNamespace

import numpy as np
import pytest

from wm_candidate_selection.world_model.pointworld import trainer
from wm_candidate_selection.world_model.pointworld.action_adapter import HandToArmActionAdapter


def test_projection_loss_keeps_persistence_and_mismatch_separate():
    pair = SimpleNamespace(idx_curr=0, idx_next=1, action_vec=np.ones(18, dtype=np.float32))
    bundle = SimpleNamespace(
        embeddings=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32), val_pairs=[pair]
    )
    adapter = HandToArmActionAdapter(hand_action_dim=18, arm_action_dim=7, strategy="wrist_only")
    metric = trainer._evaluate_out_of_domain_proxy(
        bundle=bundle, adapter=adapter, cosine_weight=0.1
    )
    hand = pair.action_vec.reshape(1, 1, -1)
    expected = 1 - np.linalg.norm(adapter.adapt(hand)) / (np.linalg.norm(hand) + 1e-6)
    assert metric["latent_persistence_loss"] == pytest.approx(1.1)
    assert metric["action_mismatch"] == pytest.approx(np.clip(expected, 0, 1))
    assert metric["final_loss"] == pytest.approx(1.1 + 0.5 * metric["action_mismatch"])
    pair.action_vec.fill(0)
    zero = trainer._evaluate_out_of_domain_proxy(bundle=bundle, adapter=adapter, cosine_weight=0.1)
    assert zero["action_mismatch"] == 0
    assert zero["final_loss"] == pytest.approx(1.1)
