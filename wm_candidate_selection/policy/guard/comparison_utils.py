from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from wm_candidate_selection.data.pipeline import load_windows
from wm_candidate_selection.evaluation.run_io import RunArtifacts as _RunArtifacts
from wm_candidate_selection.policy.shared.common import load_ordered_ids, resolve_ordered_window_ids
from wm_candidate_selection.policy.shared.data import (
    IndexedPolicyDataConfig,
    future_action_chunk_from_window,
)
from wm_candidate_selection.utils.paths import BenchmarkPaths
from wm_candidate_selection.utils.runtime_paths import normalize_window_refs


def metric_or_default(metrics: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    value = metrics.get(key, default)
    try:
        return float(value)
    except Exception:
        return float(default)


def windows_map(windows_pkl: Path) -> dict[str, Any]:
    windows = normalize_window_refs(load_windows(str(windows_pkl)))
    return {f"{row.task}/{row.episode_id}/{int(row.t0)}": row for row in windows}


def resolve_windows_pkl(config: Any, baseline: _RunArtifacts, candidate: _RunArtifacts) -> Path:
    if config.windows_pkl:
        return Path(str(config.windows_pkl))
    baseline_pkl = Path(str(baseline.manifest.get("windows_pkl", "")))
    candidate_pkl = Path(str(candidate.manifest.get("windows_pkl", "")))
    if str(baseline_pkl) != str(candidate_pkl):
        raise ValueError(
            f"Baseline/candidate windows mismatch: baseline={baseline_pkl} candidate={candidate_pkl}. Pass --windows-pkl explicitly only if intentional."  # noqa: E501
        )
    return baseline_pkl


def resolve_action_keys(baseline: _RunArtifacts, candidate: _RunArtifacts) -> tuple[str, ...]:
    baseline_keys = tuple(str(key) for key in baseline.manifest.get("action_keys", ()))
    candidate_keys = tuple(str(key) for key in candidate.manifest.get("action_keys", ()))
    if baseline_keys != candidate_keys:
        raise ValueError(
            f"Action key mismatch: baseline={baseline_keys} candidate={candidate_keys}"
        )
    if not baseline_keys:
        raise ValueError("Expected non-empty action_keys in policy_guard manifests")
    return baseline_keys


@lru_cache(maxsize=8)
def load_checkpoint_config(checkpoint_path: str) -> dict[str, Any]:
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    return dict(checkpoint.get("config") or {})


def _shape_from_manifest(manifest: Mapping[str, Any]) -> tuple[int, int] | None:
    obs_len = manifest.get("obs_len")
    pred_len = manifest.get("pred_len")
    if obs_len is not None and pred_len is not None:
        return int(obs_len), int(pred_len)
    windows_pkl = str(manifest.get("windows_pkl", ""))
    match = re.search(r"obs(\d+)_pred(\d+)", windows_pkl)
    if match:
        return int(match.group(1)), int(match.group(2))
    return None


def resolve_window_shape(
    baseline: _RunArtifacts,
    candidate: _RunArtifacts,
    windows_pkl: str | Path | None = None,
) -> tuple[int, int]:
    if windows_pkl is not None:
        match = re.search(r"obs(\d+)_pred(\d+)", str(windows_pkl))
        if match:
            return int(match.group(1)), int(match.group(2))
    for manifest in (baseline.manifest, candidate.manifest):
        shape = _shape_from_manifest(manifest)
        if shape is not None:
            return shape
        ckpt = manifest.get("checkpoint_path")
        if ckpt:
            train_cfg = load_checkpoint_config(str(ckpt))
            obs_len = train_cfg.get("obs_len")
            pred_len = train_cfg.get("pred_len")
            if obs_len is not None and pred_len is not None:
                return int(obs_len), int(pred_len)
    raise ValueError(
        "Could not resolve obs_len/pred_len from windows path, baseline/candidate manifests, or policy checkpoints"  # noqa: E501
    )


def target_chunk_for_window(
    window_id: str,
    *,
    windows_by_id: Mapping[str, Any],
    indexed_cfg: IndexedPolicyDataConfig,
) -> np.ndarray:
    window = windows_by_id.get(str(window_id))
    if window is None:
        raise KeyError(f"Window missing from windows index: {window_id}")
    action_chunk, _ = future_action_chunk_from_window(window, indexed_cfg)
    return np.asarray(action_chunk, dtype=np.float32, copy=False)


def compose_eval_rows(config: Any, baseline: _RunArtifacts, candidate: _RunArtifacts) -> list[str]:
    if bool(config.require_window_ids_file) and config.window_ids_file is None:
        raise ValueError("This benchmark requires an explicit --window-ids-file")
    window_ids = resolve_ordered_window_ids(
        requested_ids=(
            load_ordered_ids(config.window_ids_file) if config.window_ids_file is not None else None
        ),
        primary_ids=baseline.decisions_by_window.keys(),
        secondary_ids=candidate.decisions_by_window.keys(),
        limit_windows=config.limit_windows,
        single_window_index=config.single_window_index,
        item_label="single_window",
        missing_context="requested comparison windows",
    )
    if not window_ids:
        raise RuntimeError("No overlapping windows between baseline and candidate comparison runs")
    return window_ids


def comparison_output_dir(config: Any) -> Path:
    from datetime import datetime

    root = Path(
        config.output_root
        or (BenchmarkPaths.from_env().runs_root / "egodex" / "policy_chunk_compare")
    )
    return root / str(config.split) / "chunk_compare" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError("Expected at least one CSV row")
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def win_rate(rows: Sequence[Mapping[str, Any]], left_key: str, right_key: str) -> float:
    if not rows:
        return 0.0
    wins = sum(1 for row in rows if float(row[left_key]) < float(row[right_key]))
    return float(wins / len(rows))


def aggregate_prefixed(
    rows: Sequence[Mapping[str, Any]], prefix: str, metrics: Sequence[str]
) -> dict[str, float]:
    out: dict[str, float] = {}
    for metric in metrics:
        key = f"{prefix}_{metric}"
        out[key] = float(np.mean([float(row[key]) for row in rows]))
    return out


def zscore(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    if arr.size <= 1:
        return np.zeros_like(arr)
    std = float(max(arr.std(), 1e-6))
    return ((arr - float(arr.mean())) / std).astype(np.float32, copy=False)


def rank_examples(
    rows: Sequence[Mapping[str, Any]], *, limit: int
) -> dict[str, list[dict[str, Any]]]:
    if not rows:
        return {"improved": [], "worsened": [], "oversmoothed": []}
    metrics = [
        "translation_l2",
        "rotation_deg_mean",
        "velocity_l2",
        "acceleration_l2",
        "straightness_error",
        "path_length_error",
        "turning_point_error",
    ]
    matrix = []
    for metric in metrics:
        diff = np.asarray(
            [
                float(row[f"baseline_selected_{metric}"])
                - float(row[f"candidate_selected_{metric}"])
                for row in rows
            ],
            dtype=np.float32,
        )
        matrix.append(zscore(diff))
    score = np.stack(matrix, axis=1).sum(axis=1)
    oversmooth = np.asarray(
        [
            float(row["candidate_selected_oversmoothing_gap"])
            - float(row["baseline_selected_oversmoothing_gap"])
            for row in rows
        ],
        dtype=np.float32,
    )
    ordered_improved = np.argsort(-score)
    ordered_worsened = np.argsort(score)
    ordered_oversmoothed = np.argsort(-oversmooth)

    def _pack(indices: np.ndarray, value_key: str) -> list[dict[str, Any]]:
        packed: list[dict[str, Any]] = []
        for idx in indices[: int(limit)]:
            row = rows[int(idx)]
            packed.append(
                {
                    "window_id": str(row["window_id"]),
                    "value": float(
                        score[int(idx)] if value_key == "score" else oversmooth[int(idx)]
                    ),
                    "baseline_selected_translation_l2": float(
                        row["baseline_selected_translation_l2"]
                    ),
                    "candidate_selected_translation_l2": float(
                        row["candidate_selected_translation_l2"]
                    ),
                    "baseline_selected_rotation_deg_mean": float(
                        row["baseline_selected_rotation_deg_mean"]
                    ),
                    "candidate_selected_rotation_deg_mean": float(
                        row["candidate_selected_rotation_deg_mean"]
                    ),
                    "baseline_selected_oversmoothing_gap": float(
                        row["baseline_selected_oversmoothing_gap"]
                    ),
                    "candidate_selected_oversmoothing_gap": float(
                        row["candidate_selected_oversmoothing_gap"]
                    ),
                    "baseline_selected_source": str(row["baseline_selected_source"]),
                    "candidate_selected_source": str(row["candidate_selected_source"]),
                }
            )
        return packed

    return {
        "improved": _pack(ordered_improved, "score"),
        "worsened": _pack(ordered_worsened, "score"),
        "oversmoothed": _pack(ordered_oversmoothed, "oversmooth"),
    }


def example_payloads(
    *,
    ranked_examples: Mapping[str, Sequence[Mapping[str, Any]]],
    rows_by_window: Mapping[str, Mapping[str, Any]],
    baseline: _RunArtifacts,
    candidate: _RunArtifacts,
    windows_by_id: Mapping[str, Any],
    indexed_cfg: IndexedPolicyDataConfig,
) -> list[dict[str, Any]]:
    selected_ids: list[str] = []
    for bucket in ("improved", "worsened", "oversmoothed"):
        for row in ranked_examples.get(bucket, ()):
            window_id = str(row.get("window_id", "")).strip()
            if window_id and window_id not in selected_ids:
                selected_ids.append(window_id)
    payloads: list[dict[str, Any]] = []
    for window_id in selected_ids:
        baseline_row = baseline.decisions_by_window[window_id]
        candidate_row = candidate.decisions_by_window[window_id]
        target_chunk = target_chunk_for_window(
            window_id,
            windows_by_id=windows_by_id,
            indexed_cfg=indexed_cfg,
        )
        summary_row = dict(rows_by_window.get(window_id, {}))
        payloads.append(
            {
                "window_id": window_id,
                "target_action_chunk": np.asarray(target_chunk, dtype=np.float32).tolist(),
                "raw_act_action_chunk": np.asarray(
                    candidate_row["act_action_chunk"], dtype=np.float32
                ).tolist(),
                "baseline_action_chunk": np.asarray(
                    baseline_row["selected_action_chunk"], dtype=np.float32
                ).tolist(),
                "candidate_action_chunk": np.asarray(
                    candidate_row["selected_action_chunk"], dtype=np.float32
                ).tolist(),
                "baseline_selected_source": str(baseline_row["selected_source"]),
                "candidate_selected_source": str(candidate_row["selected_source"]),
                "summary_row": summary_row,
            }
        )
    return payloads
