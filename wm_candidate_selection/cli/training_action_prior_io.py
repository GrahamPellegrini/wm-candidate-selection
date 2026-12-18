"""Frozen candidate and output helpers for the training-action prior evaluator."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from wm_candidate_selection.world_model.evaluation_contract import (
    file_sha256,
    resolve_candidate_pool_k,
)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _iter_jsonl(path: Path):
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            yield payload


def _load_candidate_rows(path: Path) -> list[dict[str, Any]]:
    rows = list(_iter_jsonl(path))
    ids = [str(row.get("window_id", "")) for row in rows]
    if any(not window_id for window_id in ids):
        raise ValueError(f"{path} contains candidate row(s) without window_id")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path} contains duplicate window_id rows")
    resolve_candidate_pool_k(rows, source=str(path))
    return rows


def _candidate_tuples(row: dict[str, Any]) -> list[tuple[str, str | None, np.ndarray]]:
    out: list[tuple[str, str | None, np.ndarray]] = []
    for idx, candidate in enumerate(row["candidates"]):
        if not isinstance(candidate, dict):
            raise ValueError(f"Candidate {idx} in {row['window_id']} is not an object")
        chunk_value = candidate.get("chunk", candidate.get("action_chunk"))
        if chunk_value is None:
            raise ValueError(f"Candidate {idx} in {row['window_id']} has no chunk")
        chunk = np.asarray(chunk_value, dtype=np.float32)
        if chunk.ndim != 2:
            raise ValueError(
                f"Candidate {idx} in {row['window_id']} has invalid chunk shape {chunk.shape}"
            )
        source = str(candidate.get("source", f"diffusion_transformer_{idx}"))
        ref = candidate.get("reference_window_id")
        out.append((source, None if ref is None else str(ref), chunk))
    return out


def _copy_or_link_candidates(src: Path, dst: Path) -> None:
    if dst.exists():
        if file_sha256(dst) == file_sha256(src):
            return
        raise FileExistsError(f"Refusing to replace non-matching candidates artifact: {dst}")
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")


def _infer_output_dir(output_root: Path, *, branch: str, timestamp: str) -> Path:
    if output_root.name.startswith("20") or (output_root / "manifest.json").exists():
        return output_root
    return output_root / "test" / "diffusion_transformer_training_action_prior" / timestamp


def _parse_path_remap(values: list[str]) -> list[tuple[str, str]]:
    remaps: list[tuple[str, str]] = []
    for value in values:
        old, separator, new = str(value).partition("=")
        if not separator or not old or not new:
            raise ValueError(f"Invalid --path-remap value {value!r}; expected OLD=NEW")
        remaps.append((old.rstrip("/"), new.rstrip("/")))
    return remaps


def _remap_existing_path(path: Path, remaps: list[tuple[str, str]]) -> Path:
    path = Path(path)
    if path.exists():
        return path
    text = str(path)
    for old, new in remaps:
        if text == old or text.startswith(old + "/"):
            candidate = Path(new + text[len(old) :])
            if candidate.exists():
                return candidate
    return path


ACTION_KEYS = ("transforms/leftHand", "transforms/rightHand")

METRIC_AVERAGE_KEYS = (
    "current_goal_l2",
    "act_goal_l2",
    "selected_goal_l2",
    "act_progress",
    "selected_progress",
    "act_support_penalty",
    "selected_support_penalty",
    "act_action_ood",
    "selected_action_ood",
    "act_policy_deviation",
    "selected_policy_deviation",
    "act_transition_uncertainty",
    "selected_transition_uncertainty",
    "act_score",
    "selected_score",
    "act_immediate_loss_total",
    "selected_immediate_loss_total",
    "act_immediate_translation_l2",
    "selected_immediate_translation_l2",
    "act_immediate_endpoint_translation_l2",
    "selected_immediate_endpoint_translation_l2",
    "act_immediate_rotation_deg_mean",
    "selected_immediate_rotation_deg_mean",
    "act_selected_source_count",
    "selected_candidate_count",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast causal training-action prior evaluator for frozen DP candidates."
    )
    parser.add_argument("--candidates-jsonl", type=Path, required=True)
    parser.add_argument("--windows-pkl", type=Path, required=True)
    parser.add_argument("--action-stats", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--branch", choices=["b2", "b3"], required=True)
    parser.add_argument(
        "--b3-eligibility",
        choices=["all_candidates", "exclude_policy_baseline"],
        default="all_candidates",
        help="B3 eligibility; all_candidates matches the source selection contract",
    )
    parser.add_argument("--expected-candidate-sha256", type=str, default=None)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help=(
            "Recorded in the manifest as seed_resolved. Scoring here is deterministic given "
            "the frozen candidate pool, so this documents provenance rather than controlling "
            "any sampling."
        ),
    )
    parser.add_argument("--obs-len", type=int, default=16)
    parser.add_argument("--pred-len", type=int, default=16)
    parser.add_argument("--support-weight", type=float, default=0.0)
    parser.add_argument("--action-ood-weight", type=float, default=1.0)
    parser.add_argument("--policy-deviation-weight", type=float, default=0.0)
    parser.add_argument("--support-overlap-count", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=250)
    parser.add_argument("--timestamp", type=str, default=None)
    parser.add_argument(
        "--path-remap",
        action="append",
        default=[],
        help="Remap archived absolute dataset paths as OLD=NEW, e.g. /archived=/datasets",
    )
    return parser.parse_args()
