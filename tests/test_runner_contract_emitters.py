import pytest

from wm_candidate_selection.world_model.evaluation_contract import (
    CONTRACT_REQUIRED_FIELDS,
    candidate_selection_contract_fields,
    frame_causality_fields,
)
from wm_candidate_selection.world_model.scorer_base import CAUSAL_ACCESS, ORACLE_TERMINAL_ACCESS


def test_contract_derives_thesis_b3_and_independent_frame_causality():
    fields = candidate_selection_contract_fields(
        branch="b3",
        k=8,
        candidate_source="policy_frozen",
        selection_mode="world_model_only",
        access=CAUSAL_ACCESS,
        support_split_role="training_only",
        support_evaluation_episode_overlap_count=0,
        retrieval_scope="global",
        task_label_used_for_retrieval=False,
        policy_deviation_weight=0.0,
        obs_len=16,
        pred_len=16,
        observation_frame_offsets=[15],
    )
    assert fields["eligible_candidate_indices"] == list(range(1, 8))
    assert not fields["candidate_selection_uses_future_frames"]
    assert set(CONTRACT_REQUIRED_FIELDS) <= fields.keys()
    for access, offsets in [(CAUSAL_ACCESS, [16]), (ORACLE_TERMINAL_ACCESS, [15])]:
        emitted = frame_causality_fields(
            access=access, obs_len=16, pred_len=16, observation_frame_offsets=offsets
        )
        assert emitted["candidate_selection_uses_future_frames"]
    with pytest.raises(ValueError, match="required"):
        candidate_selection_contract_fields(
            branch="b2",
            k=5,
            candidate_source="policy_frozen",
            selection_mode="best_score",
            access=CAUSAL_ACCESS,
            support_split_role="training_only",
            support_evaluation_episode_overlap_count=0,
            retrieval_scope="global",
            task_label_used_for_retrieval=False,
            policy_deviation_weight=0.0,
            obs_len=16,
            pred_len=16,
            observation_frame_offsets=[],
        )
