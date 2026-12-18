import json
from types import SimpleNamespace

from wm_candidate_selection.world_model.lewm.artifacts import write_lewm_candidate_run


def test_lewm_candidate_rate_counts_frozen_baseline_and_records_seed(tmp_path):
    baseline = SimpleNamespace(run_dir=tmp_path, manifest={}, metrics={})
    rows = [
        dict(
            window_id=f"w{i}",
            selected_source=source,
            metrics=dict(selected_immediate_loss_total=1.0, selected_goal_l2=2.0),
        )
        for i, source in enumerate(["diffusion_transformer_0", "diffusion_transformer_1"])
    ]
    output = write_lewm_candidate_run(
        split="test",
        baseline=baseline,
        windows_pkl=tmp_path / "unused.pkl",
        output_name="diagnostic",
        emitted_rows=rows,
        candidate_count_rows=[8, 8],
        selected_counts={},
        output_root=tmp_path,
        seed=42,
    )
    metrics = json.loads((output / "metrics.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    assert metrics["act_selected_rate"] == 0.5
    assert metrics["non_act_selected_rate"] == 0.5
    assert manifest["seed_resolved"] == 42
    assert manifest["runner_family"] == "wm_candidate_selection.policy_guard_lewm.planner"
