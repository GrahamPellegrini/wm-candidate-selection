import pytest

from wm_candidate_selection.world_model.vjepa2_ac.artifact_guard import (
    _assert_candidate_source_matches_artifacts,
    _resolve_eligible_candidate_indices,
    run_policy_guard_from_artifacts,
)
from wm_candidate_selection.world_model.vjepa2_ac.guard_config import PolicyGuardConfig


def test_frozen_artifacts_cannot_be_silently_ignored():
    with pytest.raises(ValueError, match="ignored"):
        _assert_candidate_source_matches_artifacts(
            PolicyGuardConfig(diffusion_candidates_run_dir="unused")
        )


def test_generic_dexwm_path_rejected_before_weights_or_data():
    with pytest.raises(ValueError, match="not implemented"):
        run_policy_guard_from_artifacts(PolicyGuardConfig(scorer_family="dexwm"))


def test_thesis_b3_excludes_policy_candidate_for_variable_k():
    config = PolicyGuardConfig()
    assert config.b3_eligibility == "exclude_policy_baseline"
    assert _resolve_eligible_candidate_indices(
        selection_mode="world_model_only",
        is_frozen=True,
        pool_k=8,
        b3_eligibility=config.b3_eligibility,
    ) == tuple(range(1, 8))
