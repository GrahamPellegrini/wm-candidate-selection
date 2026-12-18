"""Oracle re-ranking ceiling for a policy_guard candidate pool.

Descriptive headroom analysis (issue #43): given a guard run's shared
candidate pool, compute the error a perfect scorer would achieve by always
picking the best candidate per window, and report how much of that headroom
the actual scorer captured. This is not a selection branch and does not touch
the causal protocol; the oracle sees ground truth by construction.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from wm_candidate_selection.evaluation.run_io import load_run_artifacts
from wm_candidate_selection.policy.guard.chunk_metrics import (
    action_chunk_to_tf,
    per_sample_chunk_metrics,
)
from wm_candidate_selection.policy.guard.comparison_utils import (
    target_chunk_for_window,
    windows_map,
)
from wm_candidate_selection.policy.shared.common import json_ready
from wm_candidate_selection.policy.shared.data import IndexedPolicyDataConfig
from wm_candidate_selection.utils.runtime_paths import normalize_path_for_runtime

REPORT_METRICS = ("translation_l2", "endpoint_translation_l2", "rotation_deg_mean")
BASELINE_SOURCE = "act"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute the oracle best-of-pool ceiling for a policy_guard run"
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Guard run dir containing candidates.jsonl, decisions.jsonl, manifest.json",
    )
    parser.add_argument(
        "--windows-pkl",
        type=Path,
        default=None,
        help="Override windows index; defaults to the run manifest's windows_pkl",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--limit-windows", type=int, default=None)
    return parser.parse_args()


def load_candidate_rows(run_dir: Path) -> dict[str, list[dict[str, Any]]]:
    candidates_path = run_dir / "candidates.jsonl"
    if not candidates_path.exists():
        raise FileNotFoundError(f"Missing candidates.jsonl in run dir: {run_dir}")
    rows: dict[str, list[dict[str, Any]]] = {}
    with candidates_path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows[str(row["window_id"])] = list(row["candidates"])
    return rows


def resolve_window_shape(manifest: dict[str, Any], windows_pkl: Path) -> tuple[int, int]:
    obs_len = manifest.get("obs_len")
    pred_len = manifest.get("pred_len")
    if obs_len is not None and pred_len is not None:
        return (int(obs_len), int(pred_len))
    import re

    match = re.search("obs(\\d+)_pred(\\d+)", str(windows_pkl))
    if match:
        return (int(match.group(1)), int(match.group(2)))
    raise ValueError("Could not resolve obs_len/pred_len from manifest or windows_pkl name")


def main() -> None:
    args = parse_args()
    run = load_run_artifacts(args.run_dir)
    action_keys = tuple((str(key) for key in run.manifest.get("action_keys", ())))
    if not action_keys:
        raise ValueError("Expected non-empty action_keys in run manifest")
    windows_pkl = normalize_path_for_runtime(
        args.windows_pkl or Path(str(run.manifest.get("windows_pkl", "")))
    )
    obs_len, pred_len = resolve_window_shape(run.manifest, windows_pkl)
    windows_by_id = windows_map(windows_pkl)
    candidate_rows = load_candidate_rows(Path(args.run_dir))
    indexed_cfg = IndexedPolicyDataConfig(
        windows_pkl=str(windows_pkl), action_keys=action_keys, obs_len=obs_len, pred_len=pred_len
    )
    window_ids = [wid for wid in candidate_rows if wid in run.decisions_by_window]
    if args.limit_windows is not None:
        window_ids = window_ids[: int(args.limit_windows)]
    if not window_ids:
        raise RuntimeError("No overlapping windows between candidates.jsonl and decisions.jsonl")
    per_window: dict[str, dict[str, list[float]]] = {
        role: {metric: [] for metric in REPORT_METRICS}
        for role in ("baseline", "selected", "oracle_independent", "oracle_translation_argmin")
    }
    selected_matches_oracle = 0
    baseline_is_oracle = 0
    candidate_counts: list[int] = []
    for wid in window_ids:
        candidates = candidate_rows[wid]
        sources = [str(candidate["source"]) for candidate in candidates]
        if len(set(sources)) != len(sources):
            raise ValueError(f"Duplicate candidate sources in window {wid}: {sources}")
        if BASELINE_SOURCE not in sources:
            raise ValueError(f"Window {wid} has no '{BASELINE_SOURCE}' baseline candidate")
        candidate_counts.append(len(candidates))
        chunks = np.stack(
            [np.asarray(candidate["chunk"], dtype=np.float32) for candidate in candidates], axis=0
        )
        target_chunk = target_chunk_for_window(
            wid, windows_by_id=windows_by_id, indexed_cfg=indexed_cfg
        )
        target_tf = action_chunk_to_tf(target_chunk, action_keys=action_keys).squeeze(0)
        target_tf_batch = target_tf.unsqueeze(0).expand(chunks.shape[0], -1, -1, -1, -1)
        sample = per_sample_chunk_metrics(chunks, target_tf_batch, action_keys=action_keys)
        baseline_idx = sources.index(BASELINE_SOURCE)
        selected_source = str(run.decisions_by_window[wid].get("selected_source", BASELINE_SOURCE))
        selected_idx = (
            sources.index(selected_source) if selected_source in sources else baseline_idx
        )
        translation = np.asarray(sample["translation_l2"], dtype=np.float64)
        translation_argmin = int(np.argmin(translation))
        for metric in REPORT_METRICS:
            values = np.asarray(sample[metric], dtype=np.float64)
            per_window["baseline"][metric].append(float(values[baseline_idx]))
            per_window["selected"][metric].append(float(values[selected_idx]))
            per_window["oracle_independent"][metric].append(float(values.min()))
            per_window["oracle_translation_argmin"][metric].append(
                float(values[translation_argmin])
            )
        if selected_idx == translation_argmin:
            selected_matches_oracle += 1
        if baseline_idx == translation_argmin:
            baseline_is_oracle += 1

    def mean_of(role: str, metric: str) -> float:
        return float(np.mean(per_window[role][metric]))

    metrics: dict[str, Any] = {
        "schema_version": "wm_candidate_selection.oracle_bound_eval.v1",
        "num_windows": len(window_ids),
        "run_dir": str(args.run_dir),
        "windows_pkl": str(windows_pkl),
        "action_keys": list(action_keys),
        "candidate_count_mean": float(np.mean(candidate_counts)),
        "candidate_count_max": int(np.max(candidate_counts)),
        "selected_matches_translation_oracle_rate": selected_matches_oracle / len(window_ids),
        "baseline_is_translation_oracle_rate": baseline_is_oracle / len(window_ids),
    }
    for role in per_window:
        for metric in REPORT_METRICS:
            metrics[f"{role}_{metric}"] = mean_of(role, metric)
    for metric in REPORT_METRICS:
        base = metrics[f"baseline_{metric}"]
        for role in ("selected", "oracle_independent", "oracle_translation_argmin"):
            value = metrics[f"{role}_{metric}"]
            metrics[f"{role}_{metric}_rel_change_pct"] = (
                100.0 * (value - base) / base if base else 0.0
            )
        oracle = metrics[f"oracle_translation_argmin_{metric}"]
        headroom = base - oracle
        metrics[f"selected_{metric}_headroom_capture"] = (
            (base - metrics[f"selected_{metric}"]) / headroom if headroom > 0 else 0.0
        )
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.output_root) / "oracle_bound" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(json_ready(metrics), indent=2) + "\n")
    (out_dir / "manifest.json").write_text(
        json.dumps(
            json_ready(
                {
                    "schema_version": "wm_candidate_selection.oracle_bound_eval.v1",
                    "purpose": (
                        "Descriptive oracle best-of-pool headroom analysis (issue #43); th"
                        "e oracle sees ground truth by construction and is not a selection"
                        " branch."
                    ),
                    "run_dir": str(args.run_dir),
                    "source_manifest_run_name": run.manifest.get("run_name"),
                    "windows_pkl": str(windows_pkl),
                    "obs_len": obs_len,
                    "pred_len": pred_len,
                    "limit_windows": args.limit_windows,
                    "baseline_source": BASELINE_SOURCE,
                    "created_at": datetime.now().isoformat(),
                }
            ),
            indent=2,
        )
        + "\n"
    )
    print(out_dir)
    for metric in REPORT_METRICS:
        print(json.dumps({key: value for key, value in metrics.items() if metric in key}))


if __name__ == "__main__":
    main()
