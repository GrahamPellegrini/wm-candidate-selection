import json
from dataclasses import asdict

import pytest

from wm_candidate_selection.convergence.exposure import plan_exposure
from wm_candidate_selection.evaluation.convergence import find_elbow_point, load_convergence_results
from wm_candidate_selection.evaluation.summary import build_branch_summary, write_report_assets


def test_missing_values_and_units(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"metric_units": {"translation": "m"}}))
    (tmp_path / "metrics.json").write_text(json.dumps({"selected_immediate_translation_l2": 0.01}))
    row = build_branch_summary({"b1": tmp_path})[0]
    assert row["translation_l2"] == 0.01
    assert row["rotation_deg_mean"] is None
    assert row["metric_units"] == {"translation": "m"}
    output = write_report_assets(branch_runs={"b1": tmp_path}, output_dir=tmp_path / "report")
    assert json.loads((output / "branches.json").read_text())[0] == row
    assert "0.01" in (output / "branches.csv").read_text()


def test_v3_curve_and_incompatible_metrics(tmp_path):
    for size, loss in [("1k", 1.0), ("5k", 0.98)]:
        root = tmp_path / "act" / size
        root.mkdir(parents=True)
        payload = asdict(plan_exposure(model_type="act", sample_size=size))
        payload.update(
            status="completed",
            metric_type="loss",
            metric_name="best_eval_loss",
            metric_source="chosen/manifest.json",
            metrics={"final_loss": loss},
        )
        (root / "result.json").write_text(json.dumps(payload))
    points = load_convergence_results("act", tmp_path)
    assert [p.sample_size for p in points] == [960, 4992]
    assert find_elbow_point(points) == (4992, 0.98)
    with pytest.raises(ValueError):
        find_elbow_point([])
    payload["metric_name"] = "another_loss"
    (root / "result.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="different units or metrics"):
        load_convergence_results("act", tmp_path)
