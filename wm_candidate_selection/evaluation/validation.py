from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from wm_candidate_selection.world_model.evaluation_contract import (
    file_sha256,
    resolve_candidate_pool_k,
)

TRAINING_SUPPORT_ROLES = frozenset({"training_only", "training_split"})


@dataclass
class FairEvaluationValidation:
    status: str
    branch: str
    candidate_run_dir: str
    guard_run_dir: str
    expected_windows: int
    candidate_file_sha256: str | None = None
    candidate_windows: int = 0
    decision_windows: int = 0
    support_role: str | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object at {path}")
    return payload


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            yield payload


def _source_candidate_index(source: str) -> int | None:
    if source == "act":
        return 0
    for prefix in ("diffusion_", "diffusion_transformer_", "act_prior_"):
        if source.startswith(prefix):
            suffix = source[len(prefix) :]
            if suffix.isdigit():
                return int(suffix)
    return None


def _decision_candidate_indices(decision: Mapping[str, Any]) -> list[int]:
    rows = decision.get("candidate_decompositions", ())
    indices: list[int] = []
    if isinstance(rows, Sequence):
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            explicit = row.get("candidate_index")
            if explicit is not None:
                indices.append(int(explicit))
                continue
            inferred = _source_candidate_index(str(row.get("source", "")))
            if inferred is not None:
                indices.append(inferred)
    if indices:
        return indices
    scores = decision.get("scores")
    if isinstance(scores, Mapping):
        sources = scores.get("sources", ())
        if isinstance(sources, Sequence):
            return [
                index
                for source in sources
                if (index := _source_candidate_index(str(source))) is not None
            ]
    return []


def validate_causal_frozen_candidate_run(
    *,
    candidate_run_dir: Path,
    guard_run_dir: Path,
    branch: str,
    expected_windows: int = 7607,
    require_training_support: bool = True,
    expected_candidate_sha256: str | None = None,
    expected_candidate_source: str = "diffusion_frozen",
) -> FairEvaluationValidation:
    branch_name = str(branch).lower()
    if branch_name not in {"b2", "b3"}:
        raise ValueError(f"branch must be b2 or b3, got {branch}")
    candidate_root = Path(candidate_run_dir)
    guard_root = Path(guard_run_dir)
    report = FairEvaluationValidation(
        status="invalid",
        branch=branch_name,
        candidate_run_dir=str(candidate_root),
        guard_run_dir=str(guard_root),
        expected_windows=int(expected_windows),
    )
    candidate_path = candidate_root / "candidates.jsonl"
    manifest_path = guard_root / "manifest.json"
    decisions_path = guard_root / "decisions.jsonl"
    metrics_path = guard_root / "metrics.json"
    for path in (candidate_path, manifest_path, decisions_path, metrics_path):
        if not path.is_file():
            report.errors.append(f"Missing required artifact: {path}")
    if report.errors:
        return report

    report.candidate_file_sha256 = file_sha256(candidate_path)
    if (
        expected_candidate_sha256 is not None
        and report.candidate_file_sha256 != expected_candidate_sha256
    ):
        report.errors.append(
            "Frozen candidate artifact does not match the preregistered hash "
            f"({report.candidate_file_sha256} != {expected_candidate_sha256})"
        )
    candidate_rows = list(_iter_jsonl(candidate_path))
    try:
        pool_k = resolve_candidate_pool_k(candidate_rows, source=str(candidate_path))
    except ValueError as exc:
        report.errors.append(str(exc))
        return report
    candidate_ids: list[str] = []
    for row_number, row in enumerate(candidate_rows, start=1):
        window_id = str(row.get("window_id", ""))
        candidates = row.get("candidates")
        if not window_id:
            report.errors.append(f"Candidate row {row_number} has no window_id")
            continue
        if not isinstance(candidates, Sequence) or len(candidates) != pool_k:
            report.errors.append(
                f"Candidate row {window_id} has "
                f"{len(candidates) if isinstance(candidates, Sequence) else 'invalid'} candidates; "
                f"expected {pool_k}"
            )
        elif expected_candidate_source == "policy_frozen":
            sources = [
                str(candidate.get("source", ""))
                for candidate in candidates
                if isinstance(candidate, Mapping)
            ]
            if sources != ["act", *[f"act_prior_{i}" for i in range(1, pool_k)]]:
                report.errors.append(
                    f"Candidate row {window_id} has invalid ACT source order: {sources}"
                )
        candidate_ids.append(window_id)
    report.candidate_windows = len(candidate_ids)
    if len(set(candidate_ids)) != len(candidate_ids):
        report.errors.append("Candidate artifact contains duplicate window IDs")
    if len(candidate_ids) != int(expected_windows):
        report.errors.append(
            f"Candidate artifact has {len(candidate_ids)} windows; expected {expected_windows}"
        )

    manifest = _read_json(manifest_path)
    if str(manifest.get("candidate_source", "")) != expected_candidate_source:
        report.errors.append(
            f"candidate_source={manifest.get('candidate_source')!r}; "
            f"expected {expected_candidate_source!r}"
        )
    goal_source = manifest.get("goal_source")
    if goal_source is not None and str(goal_source) != "none":
        report.errors.append(f"goal_source={goal_source!r}; expected 'none'")
    if manifest.get("candidate_selection_uses_future_frames") is not False:
        report.errors.append("Manifest does not prove candidate_selection_uses_future_frames=false")
    if manifest.get("candidate_selection_uses_target_actions") is not False:
        report.errors.append(
            "Manifest does not prove candidate_selection_uses_target_actions=false"
        )
    expected_selection_mode = "best_score" if branch_name == "b2" else "world_model_only"
    if str(manifest.get("selection_mode", "")) != expected_selection_mode:
        report.errors.append(
            f"selection_mode={manifest.get('selection_mode')!r}; "
            f"expected {expected_selection_mode!r}"
        )
    if str(manifest.get("retrieval_scope", "")) != "global":
        report.errors.append(
            f"retrieval_scope={manifest.get('retrieval_scope')!r}; expected 'global'"
        )
    if manifest.get("task_label_used_for_retrieval") is not False:
        report.errors.append("Manifest does not prove task_label_used_for_retrieval=false")
    expected_eligible = list(range(pool_k)) if branch_name == "b2" else list(range(1, pool_k))
    if manifest.get("eligible_candidate_indices") != expected_eligible:
        report.errors.append(
            f"eligible_candidate_indices={manifest.get('eligible_candidate_indices')!r}; "
            f"expected {expected_eligible}"
        )
    if branch_name == "b3" and float(manifest.get("policy_deviation_weight", float("nan"))) != 0.0:
        report.errors.append("B3 requires policy_deviation_weight=0")
    manifest_candidate_hash = (
        manifest.get("diffusion_candidates_sha256")
        if expected_candidate_source == "diffusion_frozen"
        else manifest.get("frozen_candidates_sha256")
    )
    if manifest_candidate_hash != report.candidate_file_sha256:
        report.errors.append(
            "Manifest candidate hash does not match B1 candidates.jsonl "
            f"({manifest_candidate_hash!r} != {report.candidate_file_sha256!r})"
        )
    support_role = manifest.get("support_split_role", manifest.get("support_role"))
    report.support_role = None if support_role is None else str(support_role)
    if require_training_support and report.support_role not in TRAINING_SUPPORT_ROLES:
        report.errors.append(f"support role {report.support_role!r} is not training-only")
    overlap_count = manifest.get("support_evaluation_episode_overlap_count")
    if require_training_support and overlap_count != 0:
        report.errors.append(
            "Manifest does not prove support/evaluation episode overlap count is zero"
        )

    expected_indices = expected_eligible
    decision_ids: list[str] = []
    baseline_selected_count = 0
    for row_number, row in enumerate(_iter_jsonl(decisions_path), start=1):
        window_id = str(row.get("window_id", ""))
        if not window_id:
            report.errors.append(f"Decision row {row_number} has no window_id")
            continue
        actual_indices = _decision_candidate_indices(row)
        if actual_indices != expected_indices:
            report.errors.append(
                f"Decision {window_id} uses candidate indices {actual_indices}; "
                f"expected {expected_indices}"
            )
            if len(report.errors) >= 25:
                break
        selected_index = row.get("selected_candidate_index")
        if selected_index is None:
            selected_index = _source_candidate_index(str(row.get("selected_source", "")))
        if selected_index not in expected_eligible:
            report.errors.append(f"Decision {window_id} selected ineligible index {selected_index}")
        if selected_index == 0:
            baseline_selected_count += 1
        decision_ids.append(window_id)
    report.decision_windows = len(decision_ids)
    if len(set(decision_ids)) != len(decision_ids):
        report.errors.append("Decision artifact contains duplicate window IDs")
    if len(decision_ids) != int(expected_windows):
        report.errors.append(
            f"Decision artifact has {len(decision_ids)} windows; expected {expected_windows}"
        )
    if set(decision_ids) != set(candidate_ids):
        report.errors.append("Decision coverage does not match frozen candidate artifact")
    elif decision_ids != candidate_ids:
        report.warnings.append(
            "Decision order differs from candidate order; paired analysis must join by window_id"
        )
    manifest_windows = manifest.get("num_windows", manifest.get("selected_window_count"))
    if int(manifest_windows or 0) != int(expected_windows):
        report.errors.append(
            f"Manifest reports {manifest_windows!r} windows; expected {expected_windows}"
        )
    metrics = _read_json(metrics_path)
    expected_baseline_rate = baseline_selected_count / max(1, len(decision_ids))
    actual_baseline_rate = metrics.get("act_selected_rate")
    if (
        not isinstance(actual_baseline_rate, (int, float))
        or abs(float(actual_baseline_rate) - expected_baseline_rate) > 1e-12
    ):
        report.errors.append(
            "metrics.act_selected_rate does not match candidate-index-0 selections "
            f"({actual_baseline_rate!r} != {expected_baseline_rate})"
        )

    report.status = "valid" if not report.errors else "invalid"
    return report
