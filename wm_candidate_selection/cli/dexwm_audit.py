"""Audit benchmark DexWM checkpoints/extractions before benchmark use."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from wm_candidate_selection.world_model.dexwm.checkpoint import inspect_checkpoint
from wm_candidate_selection.world_model.dexwm.upstream_runtime import UpstreamDexWMRuntime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate benchmark DexWM checkpoint/extraction contract"
    )
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--features-dir", type=Path, default=None)
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--smoke-forward", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _features_report(features_dir: Path) -> dict[str, Any]:
    manifest_path = features_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"DexWM features manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    expected = {
        "model_type": "dexwm_features",
        "T": 9,
        "steps": 8,
        "num_patches": 448,
        "patch_dim": 1024,
    }
    mismatches = {
        key: {"expected": value, "actual": manifest.get(key)}
        for key, value in expected.items()
        if manifest.get(key) != value
    }
    phase2_dir = Path(str(manifest.get("phase2_frames_dir", "")))
    required_feature_files = ["patch_tokens.npy"]
    required_phase2_files = [
        "actions.npy",
        "rel_t.npy",
        "uv_kps.npy",
        "valid_kp.npy",
        "index.jsonl",
    ]
    missing_files = [name for name in required_feature_files if not (features_dir / name).exists()]
    missing_phase2_files: list[str] = []
    if phase2_dir.exists():
        missing_phase2_files = [
            name for name in required_phase2_files if not (phase2_dir / name).exists()
        ]
    else:
        missing_phase2_files = [f"{phase2_dir}/{name}" for name in required_phase2_files]
    shapes: dict[str, list[int]] = {}
    for name, root in (
        ("patch_tokens.npy", features_dir),
        ("actions.npy", phase2_dir),
        ("rel_t.npy", phase2_dir),
    ):
        path = root / name
        if path.exists():
            shapes[name] = [int(x) for x in np.load(path, mmap_mode="r").shape]
    return {
        "path": str(features_dir),
        "phase2_frames_dir": str(phase2_dir),
        "manifest": manifest,
        "mismatches": mismatches,
        "missing_files": missing_files,
        "missing_phase2_files": missing_phase2_files,
        "array_shapes": shapes,
        "valid": not mismatches and (not missing_files) and (not missing_phase2_files),
    }


def _resolve_smoke_actions(features_dir: Path, phase2_dir: Path, *, action_dim: int) -> Path:
    if action_dim == 18:
        path = features_dir / "actions_wrist_se3.npy"
    else:
        path = phase2_dir / "actions.npy"
    if not path.exists():
        raise FileNotFoundError(
            f"DexWM smoke-forward actions missing for action_dim={action_dim}: {path}"
        )
    return path


def _smoke_forward(args: argparse.Namespace, report: dict[str, Any]) -> None:
    if args.features_dir is None:
        raise ValueError("--smoke-forward requires --features-dir")
    runtime = UpstreamDexWMRuntime(
        checkpoint_path=args.checkpoint_path, repo_dir=args.repo_dir, device=args.device
    )
    tokens = np.load(args.features_dir / "patch_tokens.npy", mmap_mode="r")[:1].astype(np.float32)
    manifest = json.loads((args.features_dir / "manifest.json").read_text())
    phase2_dir = Path(str(manifest.get("phase2_frames_dir", "")))
    action_dim = int(report["checkpoint"]["action_dim"])
    actions_path = _resolve_smoke_actions(args.features_dir, phase2_dir, action_dim=action_dim)
    actions = np.load(actions_path, mmap_mode="r")[:1].astype(np.float32)
    rel_t = np.load(phase2_dir / "rel_t.npy", mmap_mode="r")[:1]
    pred, goal, pred_kps, emb_loss, kp_loss = runtime.forward_from_emb(tokens, actions, rel_t)
    report["smoke_forward"] = {
        "valid": True,
        "actions_path": str(actions_path),
        "actions_shape": [int(x) for x in actions.shape],
        "pred_shape": [int(x) for x in pred.shape],
        "goal_shape": [int(x) for x in goal.shape],
        "pred_kps_shape": [int(x) for x in pred_kps.shape],
        "emb_loss": float(emb_loss.detach().cpu().item()),
        "kp_loss": None if kp_loss is None else float(kp_loss.detach().cpu().item()),
    }


def main() -> None:
    args = parse_args()
    info = inspect_checkpoint(args.checkpoint_path, repo_dir=args.repo_dir)
    report: dict[str, Any] = {
        "schema_version": "wm_candidate_selection.dexwm_audit.v1",
        "checkpoint": {
            "path": str(info.checkpoint_path),
            "dataset": info.dataset,
            "backbone_name": info.backbone_name,
            "hidden_dim": info.hidden_dim,
            "action_dim": info.action_dim,
            "depth": info.depth,
            "num_heads": info.num_heads,
            "mlp_ratio": info.mlp_ratio,
            "data_num_context": info.data_num_context,
            "patch_size": info.patch_size,
            "input_size": info.input_size,
            "train_steps": info.train_steps,
            "state_dict_keys": info.state_dict_keys,
            "first_weight_shape": None
            if info.first_weight_shape is None
            else list(info.first_weight_shape),
        },
        "contract": {
            "checkpoint_is_upstream_dexwm": info.backbone_name == "dinov2"
            and info.action_dim in {18, 132}
            and (info.data_num_context == 8)
            and (info.first_weight_shape == (9, 448, 1024)),
            "policy_chunk_action_space": "wrist SE(3) chunks",
            "dexwm_action_space": "8x18 benchmark wrist SE(3) action differences"
            if info.action_dim == 18
            else "8x88x3 pose-pair tensors reduced upstream to 132 deltas",
            "generic_policy_guard_dexwm_valid": False,
            "generic_policy_guard_dexwm_reason": (
                "The generic guard supplies ACT/Diffusion wrist chunks to a legacy"
                " CDiT shim. Real DexWM requires upstream patch-token sequences an"
                "d full EgoDex hand/camera pose actions."
            ),
            "salvage_status": "checkpoint_valid_for_native_dexwm_runtime",
        },
    }
    if args.features_dir is not None:
        report["features"] = _features_report(args.features_dir)
    if args.smoke_forward:
        _smoke_forward(args, report)
    report["valid_for_dexwm_runtime_contract"] = bool(
        report["contract"]["checkpoint_is_upstream_dexwm"]
        and report.get("features", {}).get("valid", args.features_dir is None)
    )
    report["runtime_forward_smoked"] = bool(args.smoke_forward)
    report["valid_for_dexwm_runtime"] = bool(
        report["valid_for_dexwm_runtime_contract"]
        and (not args.smoke_forward or report.get("smoke_forward", {}).get("valid", False))
    )
    report["valid_for_generic_policy_guard"] = False
    report["valid_for_current_benchmark_claim"] = bool(
        report["valid_for_dexwm_runtime_contract"] and info.action_dim == 18
    )
    report["current_benchmark_blocker"] = (
        "Use the native observation-only frozen-candidate evaluator; polic"
        "y_guard_generic remains invalid."
    )
    payload = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
