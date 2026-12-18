"""Public import contracts used by the next CLI port stage."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module,symbol",
    [
        ("vjepa2_ac.act_adapter", "ActWorldModelAdapter"),
        ("vjepa2_ac.curriculum", "prepare_curriculum_pilot"),
        ("vjepa2_ac.artifact_guard", "run_policy_guard_from_artifacts"),
        ("vjepa2_ac.guard", "run_policy_guard"),
        ("vjepa2_ac.guard_config", "PolicyGuardConfig"),
        ("vjepa2_ac.guard_sweep", "run_policy_guard_sweep"),
        ("vjepa2_ac.guard_utils", "load_frozen_candidate_pool"),
        ("vjepa2_ac.pipeline", "build_vjepa2_ac_index"),
        ("vjepa2_ac.scorer", "Vjepa2ActionHeadScorer"),
        ("vjepa2_ac.validation_scope", "prepare_downstream_validation_bundle"),
        ("vjepa2_no_ac.model_loader", "load_vjepa2_no_ac_scorer"),
        ("vjepa2_no_ac.trainer", "run_vjepa2_no_ac_ablation"),
        ("pointworld.action_adapter", "HandToArmActionAdapter"),
        ("pointworld.scorer", "ActionDegradationScorer"),
        ("pointworld.trainer", "run_action_degradation_evaluation"),
        ("lewm.guard", "run_policy_guard_lewm"),
        ("lewm.objective_sweep", "run_lewm_objective_sweep"),
        ("lewm.scorer", "LewmRolloutScorer"),
        ("dexwm.extraction", "run_dexwm_extraction"),
        ("dexwm.native_eval", "run_dexwm_native_eval"),
        ("dexwm.native_eval", "merge_dexwm_native_shards"),
    ],
)
def test_stage5_world_model_import_contract(module, symbol):
    imported = importlib.import_module("wm_candidate_selection.world_model." + module)
    assert callable(getattr(imported, symbol))
