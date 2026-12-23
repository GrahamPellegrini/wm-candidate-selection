"""Validate lewm causal diagnostic: command arguments and benchmark operation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from wm_candidate_selection.evaluation.validation import _decision_candidate_indices
from wm_candidate_selection.world_model.evaluation_contract import (
    file_sha256,
)
from wm_candidate_selection.world_model.lewm.runtime import policy_state_chunks_to_action_deltas


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _ranks(values: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    return rankdata(values, method="average")


def _validate_run(
    run_dir: Path,
    *,
    branch: str,
    candidate_hash: str,
    expected_windows: int,
    errors: list[str],
    pool_k: int,
) -> list[dict[str, Any]]:
    manifest = _json(run_dir / "manifest.json")
    decisions = _jsonl(run_dir / "decisions.jsonl")
    expected_indices = list(range(pool_k)) if branch == "b2" else list(range(1, pool_k))
    required = {
        "evaluation_role": "training_split_diagnostic",
        "training_diagnostic": True,
        "candidate_selection_uses_future_frames": False,
        "candidate_selection_uses_target_actions": False,
        "support_split_role": "training_only",
        "support_evaluation_episode_overlap_count": 0,
        "goal_source": "none",
        "task_label_used_for_retrieval": False,
        "frozen_candidates_sha256": candidate_hash,
        "num_windows": expected_windows,
        "eligible_candidate_indices": None if branch == "b2" else list(range(1, pool_k)),
        "selection_mode": "best_score" if branch == "b2" else "world_model_only",
    }
    for key, expected in required.items():
        if manifest.get(key) != expected:
            errors.append(f"{branch} manifest {key}={manifest.get(key)!r}; expected {expected!r}")
    if branch == "b3" and float(manifest.get("policy_deviation_weight", -1)) != 0.0:
        errors.append("B3 policy_deviation_weight must be zero")
    if len(decisions) != expected_windows:
        errors.append(f"{branch} has {len(decisions)} decisions; expected {expected_windows}")
    spreads = []
    for row in decisions:
        indices = _decision_candidate_indices(row)
        if indices != expected_indices:
            errors.append(
                f"{branch} decision {row.get('window_id')} indices {indices}; "
                f"expected {expected_indices}"
            )
            break
        values = np.asarray(row.get("scores", {}).get("values", []), dtype=np.float64)
        if values.shape != (pool_k,) or not np.all(np.isfinite(values)):
            errors.append(f"{branch} has invalid scores for {row.get('window_id')}")
            break
        eligible_values = values if branch == "b2" else values[1:]
        spreads.append(float(np.ptp(eligible_values)))
    discrimination_rate = float(np.mean(np.asarray(spreads) > 1e-06)) if spreads else 0.0
    if discrimination_rate < 0.95:
        errors.append(f"{branch} score discrimination rate {discrimination_rate:.6f} < 0.95")
    return decisions


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate bounded causal LeWM diagnostic and utility gates"
    )
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--support-bank-dir", type=Path, required=True)
    parser.add_argument("--action-stats", type=Path, required=True)
    parser.add_argument("--diagnostic-export", type=Path, required=True)
    parser.add_argument("--b2-run-dir", type=Path, required=True)
    parser.add_argument("--b2-repeat-run-dir", type=Path, required=True)
    parser.add_argument("--b3-run-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--expected-windows", type=int, default=512)
    args = parser.parse_args()
    errors: list[str] = []
    candidate_path = args.selection_dir / "candidates.jsonl"
    candidate_hash = file_sha256(candidate_path)
    from wm_candidate_selection.world_model.evaluation_contract import resolve_candidate_pool_k

    pool_k = resolve_candidate_pool_k(_jsonl(candidate_path), source=str(candidate_path))
    selection_manifest = _json(args.selection_dir / "manifest.json")
    support_manifest = _json(args.support_bank_dir / "manifest.json")
    if selection_manifest.get("support_evaluation_episode_overlap_count") != 0:
        errors.append("Selection manifest does not prove zero support overlap")
    if support_manifest.get("support_evaluation_episode_overlap_count") != 0:
        errors.append("Support manifest does not prove zero diagnostic overlap")
    if support_manifest.get("support_role") != "training_only":
        errors.append("Support bank is not marked training_only")
    stats = np.load(args.action_stats)
    lower = np.asarray(stats["minimum"], dtype=np.float32).reshape(1, 1, -1)
    upper = np.asarray(stats["maximum"], dtype=np.float32).reshape(1, 1, -1)
    candidate_rows = _jsonl(candidate_path)
    if len(candidate_rows) != int(args.expected_windows):
        errors.append(
            f"Candidate artifact has {len(candidate_rows)} rows; expected {args.expected_windows}"
        )
    episode_rows = {
        (str(row["task"]), str(row["episode_id"])): row
        for row in _jsonl(args.diagnostic_export / "episode_index.jsonl")
    }
    export_h5 = h5py.File(args.diagnostic_export / "episodes.h5", "r")
    bound_violations = 0
    for row in candidate_rows:
        chunks = np.stack(
            [np.asarray(candidate["chunk"], dtype=np.float32) for candidate in row["candidates"]],
            axis=0,
        )
        if chunks.shape != (pool_k, 16, 18) or not np.all(np.isfinite(chunks)):
            errors.append(f"Invalid candidates for {row.get('window_id')}")
            break
        task, episode_id, t0_text = str(row["window_id"]).rsplit("/", 2)
        episode = episode_rows.get((task, episode_id))
        if episode is None:
            errors.append(f"Diagnostic export does not cover {row['window_id']}")
            break
        history_start = (
            int(episode["offset"]) + int(t0_text) - int(episode.get("source_frame_start", 0))
        )
        current_state = np.asarray(export_h5["state"][history_start + 15], dtype=np.float32)
        deltas = policy_state_chunks_to_action_deltas(
            [chunk for chunk in chunks], current_state=current_state
        )
        bound_violations += int(np.count_nonzero((deltas < lower) | (deltas > upper)))
    export_h5.close()
    if bound_violations:
        errors.append(f"Candidate action-bound violations: {bound_violations}")
    b2 = _validate_run(
        args.b2_run_dir,
        branch="b2",
        candidate_hash=candidate_hash,
        expected_windows=int(args.expected_windows),
        errors=errors,
        pool_k=pool_k,
    )
    b2_repeat = _validate_run(
        args.b2_repeat_run_dir,
        branch="b2",
        candidate_hash=candidate_hash,
        expected_windows=int(args.expected_windows),
        errors=errors,
        pool_k=pool_k,
    )
    _validate_run(
        args.b3_run_dir,
        branch="b3",
        candidate_hash=candidate_hash,
        expected_windows=int(args.expected_windows),
        errors=errors,
        pool_k=pool_k,
    )
    b2_by_id = {str(row["window_id"]): row for row in b2}
    repeat_by_id = {str(row["window_id"]): row for row in b2_repeat}
    if set(b2_by_id) != set(repeat_by_id):
        errors.append("B2 repeat decision coverage differs")
    else:
        for window_id in b2_by_id:
            first = np.asarray(b2_by_id[window_id]["scores"]["values"], dtype=np.float64)
            second = np.asarray(repeat_by_id[window_id]["scores"]["values"], dtype=np.float64)
            if not np.array_equal(first, second):
                errors.append(f"B2 repeat scores differ for {window_id}")
                break
    translation_delta = np.asarray(
        [
            float(row["metrics"]["selected_immediate_translation_l2"])
            - float(row["metrics"]["act_immediate_translation_l2"])
            for row in b2
        ],
        dtype=np.float64,
    )
    rotation_delta = np.asarray(
        [
            float(row["metrics"]["selected_immediate_rotation_deg_mean"])
            - float(row["metrics"]["act_immediate_rotation_deg_mean"])
            for row in b2
        ],
        dtype=np.float64,
    )
    score_margin = np.asarray(
        [
            float(row["metrics"]["selected_score"]) - float(row["metrics"]["act_score"])
            for row in b2
        ],
        dtype=np.float64,
    )
    association = float(np.corrcoef(_ranks(score_margin), _ranks(-translation_delta))[0, 1])
    if not np.isfinite(association) or association <= 0.0:
        errors.append(f"Score-margin/translation-improvement rank association is {association}")
    if float(np.mean(translation_delta)) > 0.0 and float(np.mean(rotation_delta)) > 0.0:
        errors.append("B2 worsens both translation and rotation point estimates")
    report = {
        "schema_version": "wm_candidate_selection.lewm_causal_diagnostic_validation.v1",
        "status": "valid" if not errors else "invalid",
        "expected_windows": int(args.expected_windows),
        "candidate_sha256": candidate_hash,
        "support_manifest_sha256": file_sha256(args.support_bank_dir / "manifest.json"),
        "action_stats_sha256": file_sha256(args.action_stats),
        "bound_violations": bound_violations,
        "b2_translation_delta_mean": float(np.mean(translation_delta)),
        "b2_rotation_delta_mean": float(np.mean(rotation_delta)),
        "score_margin_translation_improvement_rank_association": association,
        "errors": errors,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
