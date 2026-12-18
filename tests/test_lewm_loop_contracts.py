import numpy as np

from wm_candidate_selection.world_model.lewm.guard_checkpoint import load_checkpoint
from wm_candidate_selection.world_model.lewm.guard_loop_config import LewmGuardAccumulators
from wm_candidate_selection.world_model.lewm.guard_loop_utils import (
    candidate_chunks_from_baseline_decision,
    jsonable_planner_stats,
)


def test_resumed_state_is_copied_and_candidate_metadata_stays_intact(tmp_path):
    _, resumed = load_checkpoint(tmp_path / "missing")
    accumulator = LewmGuardAccumulators.from_resumed(resumed)
    accumulator.act_costs.append(3.0)
    assert resumed["act_costs"] == []
    assert LewmGuardAccumulators().act_costs == []
    candidates = candidate_chunks_from_baseline_decision(
        baseline_payload={
            "act_action_chunk": [[1.0, 2.0]],
            "candidate_decompositions": [
                {"source": "act"},
                {"source": "missing", "reference_window_id": "missing"},
            ],
        },
        windows_by_id={},
        cfg=None,
    )
    assert len(candidates) == 1
    assert candidates[0]["source"] == "act"
    assert candidates[0]["reference_window_id"] is None
    assert jsonable_planner_stats({"iterations": np.int64(2), "tag": "test"}) == {
        "iterations": 2.0,
        "tag": "test",
    }
