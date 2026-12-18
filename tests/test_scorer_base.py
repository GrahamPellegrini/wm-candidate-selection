from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wm_candidate_selection.world_model.evaluation_contract import assert_disjoint_episode_sources
from wm_candidate_selection.world_model.scorer_base import (
    CAUSAL_ACCESS,
    GOAL_CONDITIONAL_ACCESS,
    action_ood,
    effective_information_access,
    nearest_latent_dist,
    nearest_latent_dist_batch,
    normalize_term,
    scorer_information_access,
)
from wm_candidate_selection.world_model.support_bank import ExactGlobalLatentRetriever


def test_distances_and_empty_support():
    support = np.array([[0, 0], [3, 4]], dtype=np.float32)
    queries = np.array([[1, 0], [3, 4], [3, 0]], dtype=np.float32)
    expected = [nearest_latent_dist(q, support) for q in queries]
    np.testing.assert_allclose(nearest_latent_dist_batch(queries, support), expected)
    np.testing.assert_array_equal(nearest_latent_dist_batch(queries, support[:0]), 0)
    assert nearest_latent_dist(queries[0], support[:0]) == 0


def test_training_calibration_and_action_ood():
    values = np.array([3, 7], dtype=np.float32)
    np.testing.assert_array_equal(normalize_term("x", values, None), values)
    np.testing.assert_array_equal(normalize_term("x", values, {"x": {"std": 0}}), values)
    np.testing.assert_array_equal(normalize_term("x", values, {"x": {"mean": 3, "std": 2}}), [0, 2])
    assert action_ood(np.array([2, 4]), np.zeros(2), np.array([1, 2])) == 2


def test_information_access_fails_closed():
    with pytest.raises(TypeError, match="does not declare"):
        scorer_information_access(object())
    with pytest.raises(TypeError, match="expected InformationAccess"):
        scorer_information_access(SimpleNamespace(information_access=lambda: None))
    assert scorer_information_access(SimpleNamespace(information_access=CAUSAL_ACCESS)).is_causal
    assert effective_information_access(GOAL_CONDITIONAL_ACCESS, goal_supplied=False).is_causal
    access = effective_information_access(GOAL_CONDITIONAL_ACCESS, goal_supplied=True)
    assert not access.is_causal and access.goal_source == "oracle_terminal"


def test_training_support_is_disjoint_by_episode(tmp_path):
    train = SimpleNamespace(hdf5_path=tmp_path / "train.hdf5")
    test = SimpleNamespace(hdf5_path=tmp_path / "test.hdf5")
    assert assert_disjoint_episode_sources([test], [train]) == 0
    with pytest.raises(ValueError, match="overlaps"):
        assert_disjoint_episode_sources([test], [test])


def test_global_lookup_uses_distance_and_clamps_k():
    entries = [SimpleNamespace(latent=np.array([v, 0])) for v in (0, 10, 3)]
    lookup = ExactGlobalLatentRetriever(entries, device=torch.device("cpu"))
    assert lookup.select_batch(np.array([[2, 0]]), topk=2) == [[entries[2], entries[0]]]
    assert len(lookup.select_batch(np.array([[2, 0]]), topk=100)[0]) == 3
    with pytest.raises(ValueError, match="query shape"):
        lookup.select_batch(np.zeros((1, 3)), topk=1)
    with pytest.raises(ValueError, match="at least one"):
        ExactGlobalLatentRetriever([], device=torch.device("cpu"))
