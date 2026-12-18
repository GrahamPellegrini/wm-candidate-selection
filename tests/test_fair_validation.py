"""Validate complete variable-K artifacts and reject target-conditioned runs."""

import json

from wm_candidate_selection.evaluation.validation import validate_causal_frozen_candidate_run
from wm_candidate_selection.world_model.evaluation_contract import file_sha256


def test_variable_k_and_oracle_rejection(tmp_path):
    pool = tmp_path / "candidates.jsonl"
    pool.write_text(
        json.dumps(
            {
                "window_id": "w",
                "candidates": [
                    {"source": f"diffusion_{i}", "chunk": [[0] * 18] * 16} for i in range(8)
                ],
            }
        )
        + "\n"
    )
    manifest = dict(
        candidate_source="diffusion_frozen",
        goal_source="none",
        candidate_selection_uses_future_frames=False,
        candidate_selection_uses_target_actions=False,
        selection_mode="world_model_only",
        retrieval_scope="global",
        task_label_used_for_retrieval=False,
        eligible_candidate_indices=list(range(1, 8)),
        policy_deviation_weight=0,
        diffusion_candidates_sha256=file_sha256(pool),
        support_split_role="training_only",
        support_evaluation_episode_overlap_count=0,
        num_windows=1,
    )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "metrics.json").write_text(json.dumps({"act_selected_rate": 0}))
    (tmp_path / "decisions.jsonl").write_text(
        json.dumps(
            {
                "window_id": "w",
                "candidate_decompositions": [{"candidate_index": i} for i in range(1, 8)],
                "selected_candidate_index": 7,
            }
        )
        + "\n"
    )
    kwargs = dict(
        candidate_run_dir=tmp_path, guard_run_dir=tmp_path, branch="b3", expected_windows=1
    )
    report = validate_causal_frozen_candidate_run(**kwargs)
    assert report.status == "valid", report.errors
    manifest["candidate_selection_uses_future_frames"] = True
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    report = validate_causal_frozen_candidate_run(**kwargs)
    assert report.status == "invalid"
    assert any("future_frames" in err for err in report.errors)
