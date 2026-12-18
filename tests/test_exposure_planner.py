from dataclasses import asdict

import pytest

from wm_candidate_selection.convergence.exposure import plan_exposure, result_exposure_fields


def test_original_global_exposure_rounds_down():
    plan = plan_exposure(model_type="act", sample_size="1k")
    assert plan.global_batch_size == 64
    assert plan.optimizer_steps_requested == 15
    assert plan.effective_train_items == 960
    assert (
        result_exposure_fields(plan, optimizer_steps_completed=3)["effective_train_items_completed"]
        == 192
    )


def test_all_budget_uses_available_items_and_named_units():
    plan = plan_exposure(model_type="lewm", sample_size="all", train_items_available=101)
    assert plan.sample_budget is None
    assert plan.optimizer_steps_requested == 12
    assert plan.effective_train_items == 96
    assert plan.data_unit == "lewm_transition"
    control = plan_exposure(model_type="action_degradation", sample_size="100k")
    assert control.data_unit == "transition_pair_control"
    assert asdict(control)["effective_train_items"] == 99968


def test_unbounded_and_unknown_model():
    assert plan_exposure(model_type="act", sample_size="all").effective_train_items is None
    with pytest.raises(ValueError, match="Unknown model"):
        plan_exposure(model_type="unknown", sample_size="1k")
