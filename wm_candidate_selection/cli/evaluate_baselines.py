"""Evaluate zero-motion and constant-velocity baselines on indexed EgoDex windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def evaluate(windows_pkl: Path, *, obs_len=16, pred_len=16, action_keys=None):
    """Use only the last two observed poses; targets enter error reporting only."""
    import h5py
    import torch

    from wm_candidate_selection.data.pipeline import load_windows
    from wm_candidate_selection.policy.shared.baselines import predict_baselines
    from wm_candidate_selection.policy.shared.constants import DEFAULT_ACTION_KEYS
    from wm_candidate_selection.policy.shared.data import window_id_of

    if obs_len < 2 or pred_len < 1:
        raise ValueError("Baselines require at least two observations and one prediction")
    keys = tuple(action_keys or DEFAULT_ACTION_KEYS)
    rows = []
    for window in load_windows(windows_pkl):
        start = int(window.t0) + obs_len
        with h5py.File(window.hdf5_path, "r") as handle:
            poses = np.stack([handle[key][start - 2 : start + pred_len] for key in keys], axis=1)
        if poses.shape != (pred_len + 2, len(keys), 4, 4) or not np.isfinite(poses).all():
            raise ValueError(f"Incomplete or nonfinite pose window: {window_id_of(window)}")
        predictions = predict_baselines(
            torch.as_tensor(poses[0]), torch.as_tensor(poses[1]), pred_len
        )
        target = poses[2:]
        for name, prediction in predictions.items():
            pred = prediction.numpy()
            diff = pred[..., :3, 3] - target[..., :3, 3]
            relative = np.swapaxes(pred[..., :3, :3], -1, -2) @ target[..., :3, :3]
            cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1 + 1e-4, 1 - 1e-4)
            rows.append(
                {
                    "window_id": window_id_of(window),
                    "baseline": name,
                    "translation_l2": float(np.sqrt(np.mean(diff**2, axis=-1)).mean()),
                    "translation_euclidean_m": float(np.linalg.norm(diff, axis=-1).mean()),
                    "rotation_deg_mean": float(np.rad2deg(np.arccos(cosine)).mean()),
                }
            )
    if not rows:
        raise ValueError("Cannot evaluate an empty index")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows-pkl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--obs-len", type=int, default=16)
    parser.add_argument("--pred-len", type=int, default=16)
    parser.add_argument("--action-keys", default=None)
    parser.add_argument(
        "--references-json",
        type=Path,
        help="Optional aligned per-window errors for ACT/DP seeds 42,43,44",
    )
    args = parser.parse_args()
    rows = evaluate(
        args.windows_pkl,
        obs_len=args.obs_len,
        pred_len=args.pred_len,
        action_keys=args.action_keys.split(",") if args.action_keys else None,
    )
    metrics = {
        name: {
            metric: float(np.mean([r[metric] for r in rows if r["baseline"] == name]))
            for metric in ("translation_l2", "translation_euclidean_m", "rotation_deg_mean")
        }
        for name in ("zero_motion", "constant_velocity")
    }
    if args.references_json:
        from wm_candidate_selection.policy.shared.baselines import METRICS, summarize_results

        references = json.loads(args.references_json.read_text())
        ids = [r["window_id"] for r in rows if r["baseline"] == "zero_motion"]
        if references.pop("window_ids") != ids:
            raise ValueError("Reference window IDs/order must exactly match the index")
        for name in metrics:
            references[name] = {m: [r[m] for r in rows if r["baseline"] == name] for m in METRICS}
        metrics["pooled_comparison"] = summarize_results(references)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "decisions.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    manifest = {
        "schema_version": "wm_candidate_selection.baselines.v1",
        "windows_pkl": str(args.windows_pkl.resolve()),
        "obs_len": args.obs_len,
        "pred_len": args.pred_len,
        "candidate_selection_uses_future_frames": False,
        "candidate_selection_uses_target_actions": False,
        "metric_units": {
            "translation_l2": "metres_per_axis_rmse",
            "translation_euclidean_m": "metres",
            "rotation_deg_mean": "degrees_clamped",
        },
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(args.output_dir)


if __name__ == "__main__":
    main()
