import json
from dataclasses import replace

from wm_candidate_selection.world_model.vjepa2_ac import guard_sweep


def test_single_combination_sweep_writes_selected_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("OUTPUT_ROOT", str(tmp_path))
    metrics = dict(
        act_goal_l2=2.0,
        selected_goal_l2=1.0,
        selected_immediate_loss_total=1.0,
        act_selected_rate=0.5,
        non_act_worse_immediate_rate=0.0,
    )
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / "metrics.json").write_text(json.dumps(metrics))
    calls = []

    def fake_guard(config):
        output = tmp_path / f"guard{len(calls)}"
        output.mkdir()
        (output / "metrics.json").write_text(json.dumps(metrics))
        (output / "calibration.json").write_text("{}")
        calls.append(config)
        return output

    monkeypatch.setattr(guard_sweep, "run_policy_guard", fake_guard)
    config = replace(
        guard_sweep.PolicyGuardSweepConfig(),
        baseline_run_dir=str(baseline),
        output_root=str(tmp_path),
        override_margins=(0.1,),
        support_weights=(0.2,),
        action_ood_weights=(0.1,),
        policy_deviation_weights=(0.1,),
        retrieval_topks=(1,),
        retrieval_metrics=("latent",),
        min_progress_gains_over_act=(0.0,),
        max_support_increases_over_act=(0.5,),
        max_action_ood_increases_over_act=(0.5,),
    )
    output = guard_sweep.run_policy_guard_sweep(config)
    assert len(calls) == 2  # calibration and one grid point
    assert json.loads((output / "best_config.json").read_text())["override_margin"] == 0.1
