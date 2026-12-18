import json
from dataclasses import asdict

import pytest

from wm_candidate_selection.convergence.exposure import plan_exposure
from wm_candidate_selection.convergence.result_schema import validate_result_payload
from wm_candidate_selection.convergence.write_result import write_result


@pytest.mark.parametrize(
    "model,schema,metrics",
    [
        ("act", "policy_train_act", {"best_eval_loss": 0.1}),
        ("diffusion", "diffusion_trainer", {"best_eval_loss": 0.2}),
        ("vjepa2_ac", "vjepa2_ac_train", {"best_val_loss": 0.3}),
        ("vjepa2_no_ac", "vjepa2_no_ac_eval", {"metrics": {"final_loss": 0.4}}),
        ("action_degradation", "action_degradation_eval", {"metrics": {"final_loss": 0.5}}),
        ("lewm", "lewm_pilot", {"final_metrics": {"validate/loss_epoch": 0.0, "fit/loss": 5}}),
        ("dexwm", "dexwm_train", {"upstream_log": "train.log"}),
    ],
)
def test_pinned_result(tmp_path, model, schema, metrics):
    plan = asdict(plan_exposure(model_type=model, sample_size="1k"))
    (tmp_path / "planned_exposure.json").write_text(json.dumps(plan))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": f"wm_candidate_selection.{schema}_manifest.v1",
                "actual_train_items": 43,
                **metrics,
            }
        )
    )
    (tmp_path / "train.log").write_text("final_loss=0.6 final_emb_loss=0.4")
    result = write_result(model=model, size="1k", out_dir=tmp_path, manifest_path=manifest)
    payload = json.loads(result.read_text())
    assert validate_result_payload(payload) == []
    assert payload["actual_train_items"] == 43
    assert payload["effective_train_items"] == plan["effective_train_items"]
    if model == "lewm":
        assert payload["metrics"]["final_loss"] == 0
    payload["global_batch_size"] += 1
    assert validate_result_payload(payload)
    payload["metrics"]["final_loss"] = float("nan")
    assert any("finite" in error for error in validate_result_payload(payload))


def test_incomplete_and_mismatched_results(tmp_path):
    assert validate_result_payload({"effective_train_items": "bad"})
    (tmp_path / "planned_exposure.json").write_text(
        json.dumps(
            {
                "model_type": "act",
                "sample_size": "1k",
            }
        )
    )
    with pytest.raises(ValueError, match="does not match"):
        write_result(
            model="diffusion", size="1k", out_dir=tmp_path, manifest_path=tmp_path / "manifest.json"
        )
    with pytest.raises(FileNotFoundError):
        write_result(
            model="act", size="1k", out_dir=tmp_path, manifest_path=tmp_path / "manifest.json"
        )
