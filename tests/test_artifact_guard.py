import pytest

from wm_candidate_selection.world_model.vjepa2_ac.artifact_guard import (
    run_policy_guard_from_artifacts,
)
from wm_candidate_selection.world_model.vjepa2_ac.guard_config import PolicyGuardConfig


@pytest.mark.parametrize(
    "config,message",
    [
        (PolicyGuardConfig(require_window_ids_file=True), "window-ids-file"),
        (PolicyGuardConfig(validation_only=True), "window-ids-file"),
        (PolicyGuardConfig(goal_source="invalid"), "goal_source"),
        (PolicyGuardConfig(require_explicit_artifacts=True), "checkpoint-path"),
        (PolicyGuardConfig(candidate_source="policy_frozen"), "frozen-policy-candidates-run-dir"),
    ],
)
def test_guard_validates_artifact_contract_before_loading(config, message):
    with pytest.raises(ValueError, match=message):
        run_policy_guard_from_artifacts(config)
