import json

import pytest

from wm_candidate_selection.cli.training_action_prior_io import (
    _candidate_tuples,
    _copy_or_link_candidates,
    _load_candidate_rows,
)
from wm_candidate_selection.policy.guard.selection_metrics import baseline_selection_rates
from wm_candidate_selection.world_model.evaluation_contract import (
    resolve_branch_eligibility,
    resolve_candidate_pool_k,
)


def test_flexible_pool_and_eligibility(tmp_path):
    row = {
        "window_id": "task/1/0",
        "candidates": [
            {"source": f"diffusion_transformer_{i}", "chunk": [[i, i]]} for i in range(3)
        ],
    }
    path = tmp_path / "candidates.jsonl"
    path.write_text(json.dumps(row) + "\n")
    assert resolve_candidate_pool_k(_load_candidate_rows(path)) == 3
    assert len(_candidate_tuples(row)) == 3
    assert resolve_branch_eligibility("b3", 3) == (0, 1, 2)
    assert resolve_branch_eligibility("b3", 3, b3_eligibility="exclude_policy_baseline") == (1, 2)
    with pytest.raises(ValueError, match="Ragged"):
        resolve_candidate_pool_k([row, {"candidates": [0]}])
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        _load_candidate_rows(path)


def test_candidate_artifact_identity(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.write_text("frozen")
    _copy_or_link_candidates(source, target)
    _copy_or_link_candidates(source, target)
    assert target.read_text() == "frozen"
    other = tmp_path / "other"
    other.write_text("different")
    with pytest.raises(FileExistsError, match="non-matching"):
        _copy_or_link_candidates(other, target)


def test_baseline_rate_accepts_both_policy_families():
    for label in ("act", "diffusion_transformer_0"):
        rates = baseline_selection_rates({label: 2, "act_prior_1": 2}, num_windows=4)
        assert rates == {"act_selected_rate": 0.5, "non_act_selected_rate": 0.5}
