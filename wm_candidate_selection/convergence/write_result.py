"""Write a validated convergence cell from a training manifest and exposure plan."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from wm_candidate_selection.convergence.result_schema import validate_result_payload


def _read_manifest(path: Path, schema_prefix: str) -> Path:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not str(payload.get("schema_version", "")).startswith(schema_prefix + "."):
        raise ValueError(f"Unexpected manifest schema in {path}")
    return path


def _metric_act(out_dir: Path) -> tuple[str, str, Path, dict[str, Any]]:
    mf = _read_manifest(out_dir, "wm_candidate_selection.policy_train_act_manifest")
    d = json.loads(mf.read_text(encoding="utf-8"))
    final_loss = float(d["best_eval_loss"])
    return "loss", "best_eval_loss", mf, {"final_loss": final_loss, "best_eval_loss": final_loss}


def _metric_diffusion(out_dir: Path) -> tuple[str, str, Path, dict[str, Any]]:
    mf = _read_manifest(out_dir, "wm_candidate_selection.diffusion_trainer_manifest")
    d = json.loads(mf.read_text(encoding="utf-8"))
    final_loss = float(d["best_eval_loss"])
    return "loss", "best_eval_loss", mf, {"final_loss": final_loss, "best_eval_loss": final_loss}


def _metric_vjepa2_ac(out_dir: Path) -> tuple[str, str, Path, dict[str, Any]]:
    mf = _read_manifest(out_dir, "wm_candidate_selection.vjepa2_ac_train_manifest")
    d = json.loads(mf.read_text(encoding="utf-8"))
    final_loss = float(d["best_val_loss"])
    return (
        "loss",
        "best_val_loss",
        mf,
        {
            "final_loss": final_loss,
            "best_val_loss": final_loss,
            "epochs_completed": d.get("epochs_completed"),
        },
    )


def _metric_vjepa2_no_ac(out_dir: Path) -> tuple[str, str, Path, dict[str, Any]]:
    mf = _read_manifest(out_dir, "wm_candidate_selection.vjepa2_no_ac_eval_manifest")
    d = json.loads(mf.read_text(encoding="utf-8"))
    metrics = dict(d.get("metrics", {}))
    return "loss", d.get("metric_name", "action_blind_persistence_loss"), mf, metrics


def _metric_action_degradation(out_dir: Path) -> tuple[str, str, Path, dict[str, Any]]:
    mf = _read_manifest(out_dir, "wm_candidate_selection.action_degradation_eval_manifest")
    d = json.loads(mf.read_text(encoding="utf-8"))
    metrics = dict(d.get("metrics", {}))
    return "loss", d.get("metric_name", "action_degradation_out_of_domain_proxy_loss"), mf, metrics


def _metric_dexwm(out_dir: Path) -> tuple[str, str, Path, dict[str, Any]]:
    mf = _read_manifest(out_dir, "wm_candidate_selection.dexwm_train_manifest")
    d = json.loads(mf.read_text(encoding="utf-8"))
    upstream_log_container = d.get("upstream_log", "")
    upstream_log = Path(upstream_log_container)
    if not upstream_log.is_absolute():
        upstream_log = mf.parent / upstream_log
    final_loss = None
    final_emb_loss = None
    final_kp_loss = None
    if upstream_log.is_file():
        log_text = upstream_log.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"final_loss=([0-9.eE+\-]+)", log_text)
        if m:
            final_loss = float(m.group(1))
        m = re.search(r"final_emb_loss=([0-9.eE+\-]+)", log_text)
        if m:
            final_emb_loss = float(m.group(1))
        m = re.search(r"final_kp_loss=([0-9.eE+\-]+)", log_text)
        if m:
            final_kp_loss = float(m.group(1))
    if final_loss is None:
        raise ValueError(f"Could not extract final_loss from DexWM log: {upstream_log}")
    metrics: dict[str, Any] = {"final_loss": final_loss}
    if final_emb_loss is not None:
        metrics["final_emb_loss"] = final_emb_loss
    if final_kp_loss is not None:
        metrics["final_kp_loss"] = final_kp_loss
    return "loss", "dexwm_final_loss", mf, metrics


def _metric_lewm(out_dir: Path) -> tuple[str, str, Path, dict[str, Any]]:
    mf = _read_manifest(out_dir, "wm_candidate_selection.lewm_pilot_manifest")
    d = json.loads(mf.read_text(encoding="utf-8"))
    final_metrics = d.get("final_metrics") or {}
    # Manifest uses fit/loss (not validate/loss_epoch which was a schema expectation mismatch)
    primary_loss = final_metrics.get("validate/loss_epoch", final_metrics.get("fit/loss"))
    if primary_loss is None:
        raise ValueError(f"No fit/loss or validate/loss_epoch in LeWM final_metrics: {mf}")
    metric_name = (
        "lewm_validate_loss_epoch" if "validate/loss_epoch" in final_metrics else "lewm_fit_loss"
    )
    metrics: dict[str, Any] = {"final_loss": float(primary_loss)}
    for k in (
        "validate/loss_epoch",
        "validate/pred_loss_epoch",
        "validate/sigreg_loss_epoch",
        "fit/loss",
        "fit/pred_loss",
        "fit/sigreg_loss",
    ):
        if k in final_metrics:
            metrics[k] = float(final_metrics[k])
    return "loss", metric_name, mf, metrics


_METRIC_FNS = {
    "act": _metric_act,
    "diffusion": _metric_diffusion,
    "vjepa2_ac": _metric_vjepa2_ac,
    "vjepa2_no_ac": _metric_vjepa2_no_ac,
    "action_degradation": _metric_action_degradation,
    "dexwm": _metric_dexwm,
    "lewm": _metric_lewm,
}


def write_result(
    *,
    model: str,
    size: str,
    out_dir: Path,
    split: str = "train_part1_2_3",
    manifest_path: Path,
    git_commit: str | None = None,
) -> Path:
    """Write result.json for one convergence cell; returns the written path."""
    out_dir = Path(out_dir)
    planned_path = out_dir / "planned_exposure.json"
    if not planned_path.exists():
        raise FileNotFoundError(f"planned_exposure.json not found: {planned_path}")

    plan = json.loads(planned_path.read_text(encoding="utf-8"))

    if model not in _METRIC_FNS:
        raise ValueError(f"Unknown model: {model!r}. Known: {sorted(_METRIC_FNS)}")

    metric_fn = _METRIC_FNS[model]
    if plan["model_type"] != model or plan["sample_size"] != size:
        raise ValueError("Exposure plan does not match the requested model/size")
    metric_type, metric_name, manifest_path, metrics = metric_fn(Path(manifest_path))

    payload: dict[str, Any] = {
        "schema_version": "wm_candidate_selection.convergence_result.v3",
        "study_id": plan.get("study_id", "egodex_1_v3"),
        "status": "completed",
        "model_type": model,
        "sample_size": size,
        "split": split,
        "data_unit": plan["data_unit"],
        "per_device_batch_size": int(plan["per_device_batch_size"]),
        "world_size": int(plan["world_size"]),
        "grad_accumulation": int(plan["grad_accumulation"]),
        "global_batch_size": int(plan["global_batch_size"]),
        "optimizer_steps_requested": plan["optimizer_steps_requested"],
        "effective_train_items": plan["effective_train_items"],
        "metric_type": metric_type,
        "metric_name": metric_name,
        "metric_source": str(manifest_path),
        "metrics": metrics,
        "script_entrypoint": "scripts/run.py converge",
    }
    # Planned opportunities are not evidence of actual consumption.
    source = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("actual_train_items", "train_device", "train_process_count", "seed"):
        if key in source:
            payload[key] = source[key]
    if git_commit:
        payload["git_commit"] = git_commit

    errors = validate_result_payload(payload)
    if errors:
        raise ValueError(
            f"result.json validation failed for {model}/{size}:\n"
            + "\n".join(f"  {e}" for e in errors)
        )

    result_path = out_dir / "result.json"
    result_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return result_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write v3 convergence result.json")
    parser.add_argument("--model", required=True, choices=sorted(_METRIC_FNS))
    parser.add_argument("--size", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--manifest-path", type=Path, required=True)
    parser.add_argument("--split", default="train_part1_2_3")
    parser.add_argument("--git-commit", default=None)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        result_path = write_result(
            model=args.model,
            size=args.size,
            out_dir=args.out_dir,
            split=args.split,
            manifest_path=args.manifest_path,
            git_commit=args.git_commit,
        )
        print(f"[write_result] wrote {result_path}")
        return 0
    except Exception as exc:
        print(f"[write_result] FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
