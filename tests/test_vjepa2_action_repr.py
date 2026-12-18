import numpy as np
import pytest

from wm_candidate_selection.world_model.vjepa2_ac.action_repr import (
    ActionConditioningSpec,
    expected_action_dim,
    summarize_policy_chunk,
)


@pytest.mark.parametrize(
    "representation,width", [("policy_state_delta", 18), ("policy_chunk_delta", 36)]
)
def test_action_summary_preserves_order_and_state_offset(representation, width):
    spec = ActionConditioningSpec(action_repr=representation, pred_len=2)
    state = np.arange(18, dtype=np.float32)
    chunk = np.stack([state + 1, state + 3])
    result = summarize_policy_chunk(current_state=state, action_chunk=chunk, spec=spec)
    expected = chunk[-1] - state if width == 18 else (chunk - state).reshape(-1)
    np.testing.assert_array_equal(result, expected)
    assert expected_action_dim(spec) == width
    assert result.dtype == np.float32


def test_summary_rejects_bad_width_and_raw_matrix_representation():
    with pytest.raises(ValueError, match="width mismatch"):
        summarize_policy_chunk(
            current_state=np.zeros(18), action_chunk=np.zeros((2, 9)), spec=ActionConditioningSpec()
        )
    with pytest.raises(ValueError, match="only supports"):
        summarize_policy_chunk(
            current_state=np.zeros(16),
            action_chunk=np.zeros((2, 16)),
            spec=ActionConditioningSpec(action_repr="hdf5_delta", action_keys=("left",)),
        )
