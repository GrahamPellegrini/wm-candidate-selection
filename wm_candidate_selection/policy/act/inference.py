from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from wm_candidate_selection.data.pipeline import load_windows
from wm_candidate_selection.policy.act.act import load_act_policy_runtime, stats_device_dict
from wm_candidate_selection.policy.guard.chunk_metrics import (
    aggregate_chunk_metrics,
    per_sample_chunk_metrics,
)
from wm_candidate_selection.policy.shared.common import (
    apply_index_selection,
    json_ready,
    load_ordered_ids,
)
from wm_candidate_selection.policy.shared.data import (
    IndexedPolicyDataConfig,
    build_policy_data_bundle,
    filter_windows_by_ids,
    resolve_device,
)
from wm_candidate_selection.policy.shared.transforms import se3_regression_metrics
from wm_candidate_selection.utils.paths import BenchmarkPaths


@dataclass(frozen=True)
class ActInferenceConfig:
    checkpoint_path: str
    split: str = "train_part1"
    windows_pkl: str | None = None
    batch_size: int | None = None
    num_workers: int = 4
    pin_memory: bool = True
    device: str = "auto"
    output_root: str | None = None
    eval_ratio: float | None = None
    sampler_seed: int | None = None
    seed: int | None = None
    max_eval_batches: int | None = 200
    limit_windows: int | None = None
    single_window_index: int | None = None
    window_ids_file: str | None = None
    evaluation_mode: str = "policy_only"


def _load_training_config(checkpoint: dict[str, Any]) -> dict[str, Any]:
    cfg = checkpoint.get("config")
    if not isinstance(cfg, dict):
        raise ValueError("Checkpoint missing training config")
    return cfg


def run_act_inference(config: ActInferenceConfig) -> Path:
    started_at = time.perf_counter()
    device = resolve_device(config.device)
    checkpoint = torch.load(str(config.checkpoint_path), map_location="cpu")
    runtime, stats = load_act_policy_runtime(checkpoint, device=device)
    train_cfg = _load_training_config(checkpoint)

    windows_pkl = str(config.windows_pkl or train_cfg["windows_pkl"])
    batch_size = int(config.batch_size or train_cfg["batch_size"])
    eval_ratio = float(
        config.eval_ratio if config.eval_ratio is not None else train_cfg["eval_ratio"]
    )
    seed = int(config.seed if config.seed is not None else train_cfg["seed"])
    sampler_seed = int(
        config.sampler_seed
        if config.sampler_seed is not None
        else train_cfg.get("sampler_seed", seed)
    )

    data_cfg = IndexedPolicyDataConfig(
        windows_pkl=windows_pkl,
        split=str(config.split),
        observation_keys=tuple(train_cfg["observation_keys"]),
        action_keys=tuple(train_cfg["action_keys"]),
        obs_len=int(train_cfg["obs_len"]),
        pred_len=int(train_cfg["pred_len"]),
        image_size=int(train_cfg["image_size"]),
        batch_size=batch_size,
        eval_ratio=eval_ratio,
        stats_samples=int(train_cfg["stats_samples"]),
        num_workers=int(config.num_workers),
        pin_memory=bool(config.pin_memory),
        task_balanced=False,
        epoch_samples=None,
        sampler_seed=sampler_seed,
        seed=seed,
    )
    bundle = build_policy_data_bundle(data_cfg)
    stats_device = stats_device_dict(stats, device)

    if config.window_ids_file is not None:
        selected_ids = load_ordered_ids(config.window_ids_file)
        all_windows = load_windows(windows_pkl)
        eval_rows = filter_windows_by_ids(all_windows, selected_ids)
        eval_rows = apply_index_selection(
            eval_rows,
            limit_windows=config.limit_windows,
            single_window_index=config.single_window_index,
            item_label="single_window",
        )
    else:
        eval_rows = bundle.eval_windows if bundle.eval_windows else bundle.train_windows
        eval_rows = apply_index_selection(
            eval_rows,
            limit_windows=config.limit_windows,
            single_window_index=config.single_window_index,
            item_label="single_window",
        )

    eval_dataset_cfg = IndexedPolicyDataConfig(
        windows_pkl=windows_pkl,
        split=str(config.split),
        observation_keys=tuple(train_cfg["observation_keys"]),
        action_keys=tuple(train_cfg["action_keys"]),
        obs_len=int(train_cfg["obs_len"]),
        pred_len=int(train_cfg["pred_len"]),
        image_size=int(train_cfg["image_size"]),
        batch_size=batch_size,
        eval_ratio=0.0,
        stats_samples=1,
        num_workers=int(config.num_workers),
        pin_memory=bool(config.pin_memory),
        task_balanced=False,
        seed=seed,
    )
    from torch.utils.data import DataLoader

    from wm_candidate_selection.policy.shared.data import IndexedPolicyDataset, policy_collate

    dataset = IndexedPolicyDataset(eval_rows, eval_dataset_cfg)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(config.num_workers),
        pin_memory=bool(config.pin_memory),
        drop_last=False,
        collate_fn=policy_collate,
    )

    checkpoint_path = Path(config.checkpoint_path)
    checkpoint_run_id = checkpoint_path.parent.name
    output_root = Path(
        config.output_root or (BenchmarkPaths.from_env().runs_root / "egodex" / "policy_eval")
    )
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output_dir = (
        output_root / str(config.split) / str(train_cfg["run_name"]) / checkpoint_run_id / stamp
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_rows: list[dict[str, float]] = []
    pred_path = output_dir / "predictions.jsonl"
    decisions_path = output_dir / "decisions.jsonl"
    with pred_path.open("w", encoding="utf-8") as handle:
        with decisions_path.open("w", encoding="utf-8") as decisions_handle:
            for batch_idx, batch in enumerate(loader):
                if config.max_eval_batches is not None and batch_idx >= int(
                    config.max_eval_batches
                ):
                    break
                pred_action = runtime.predict_action_chunk(batch, stats=stats_device, device=device)
                tgt_tf = batch["tgt_tf"].to(device, non_blocking=True).float()
                for sample_idx, meta in enumerate(batch["meta"]):
                    sample_metrics = se3_regression_metrics(
                        pred_action[sample_idx : sample_idx + 1],
                        tgt_tf[sample_idx : sample_idx + 1],
                        action_keys=tuple(train_cfg["action_keys"]),
                    )
                    sample_metrics.update(
                        aggregate_chunk_metrics(
                            per_sample_chunk_metrics(
                                pred_action[sample_idx : sample_idx + 1],
                                tgt_tf[sample_idx : sample_idx + 1],
                                action_keys=tuple(train_cfg["action_keys"]),
                            )
                        )
                    )
                    decision_metrics = {
                        "act_goal_l2": float(sample_metrics["translation_l2"]),
                        "selected_goal_l2": float(sample_metrics["translation_l2"]),
                        "act_immediate_loss_total": float(sample_metrics["loss_total"]),
                        "selected_immediate_loss_total": float(sample_metrics["loss_total"]),
                        "act_immediate_translation_l2": float(sample_metrics["translation_l2"]),
                        "selected_immediate_translation_l2": float(
                            sample_metrics["translation_l2"]
                        ),
                        "act_immediate_rotation_deg_mean": float(
                            sample_metrics["rotation_deg_mean"]
                        ),
                        "selected_immediate_rotation_deg_mean": float(
                            sample_metrics["rotation_deg_mean"]
                        ),
                        "act_selected_source_count": 1,
                        "selected_candidate_count": 1,
                    }
                    decision_metrics.update(
                        {f"selected_{key}": float(value) for key, value in sample_metrics.items()}
                    )
                    decision_metrics.update(
                        {f"act_{key}": float(value) for key, value in sample_metrics.items()}
                    )
                    metrics_rows.append(sample_metrics)
                    handle.write(
                        json.dumps(
                            {
                                "window_id": f"{meta['task']}/{meta['episode_id']}/{meta['t0']}",
                                "meta": meta,
                                "pred_action": pred_action[sample_idx].detach().cpu().tolist(),
                                "metrics": sample_metrics,
                            }
                        )
                        + "\n"
                    )
                    decisions_handle.write(
                        json.dumps(
                            {
                                "window_id": f"{meta['task']}/{meta['episode_id']}/{meta['t0']}",
                                "meta": meta,
                                "selection_mode": str(config.evaluation_mode),
                                "selected_source": "act",
                                "selected_reference_window_id": None,
                                "act_rank": 1,
                                "best_non_act_margin_over_act": 0.0,
                                "override_reason": "policy_only",
                                "scores": {"sources": ["act"], "values": [0.0]},
                                "candidate_decompositions": [
                                    {
                                        "source": "act",
                                        "reference_window_id": None,
                                        "score": 0.0,
                                        "raw": {
                                            "progress": 0.0,
                                            "support_penalty": 0.0,
                                            "action_ood": 0.0,
                                            "policy_deviation": 0.0,
                                            "transition_uncertainty": 0.0,
                                            "goal_l2": float(sample_metrics["translation_l2"]),
                                        },
                                        "normalized": {
                                            "progress": 0.0,
                                            "support_penalty": 0.0,
                                            "action_ood": 0.0,
                                            "policy_deviation": 0.0,
                                            "transition_uncertainty": 0.0,
                                        },
                                        "delta_vs_act": {
                                            "progress_gain": 0.0,
                                            "support_increase": 0.0,
                                            "action_ood_increase": 0.0,
                                            "policy_deviation_increase": 0.0,
                                            "uncertainty_increase": 0.0,
                                            "score_margin_over_act": 0.0,
                                        },
                                    }
                                ],
                                "metrics": decision_metrics,
                                "act_action_chunk": pred_action[sample_idx].detach().cpu().tolist(),
                                "selected_action_chunk": pred_action[sample_idx]
                                .detach()
                                .cpu()
                                .tolist(),
                            }
                        )
                        + "\n"
                    )

    if not metrics_rows:
        raise RuntimeError("Inference produced no predictions")

    metrics_summary = {
        key: float(sum(row[key] for row in metrics_rows) / len(metrics_rows))
        for key in metrics_rows[0].keys()
    }
    metrics_summary.update(
        {
            "num_windows": int(len(metrics_rows)),
            "candidate_count_mean": 1.0,
            "candidate_count_max": 1.0,
            "candidate_count_min": 1.0,
            "runtime_seconds": float(time.perf_counter() - started_at),
            "selected_source_rate_act": 1.0,
            "selected_source_rate_non_act": 0.0,
            "policy_branch": 1,
            "evaluation_mode": str(config.evaluation_mode),
            "controller_family": "policy_only",
        }
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics_summary, indent=2), encoding="utf-8"
    )
    (output_dir / "config.json").write_text(
        json.dumps(json_ready(asdict(config)), indent=2), encoding="utf-8"
    )
    (output_dir / "window_ids.txt").write_text(
        "\n".join([f"{row.task}/{row.episode_id}/{int(row.t0)}" for row in eval_rows]) + "\n",
        encoding="utf-8",
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "wm_candidate_selection.policy_act_inference_manifest.v1",
                "evaluation_mode": str(config.evaluation_mode),
                "policy_branch": "1",
                "controller_family": "policy_only",
                "checkpoint_path": str(checkpoint_path),
                "windows_pkl": windows_pkl,
                "split": str(config.split),
                "observation_keys": list(train_cfg["observation_keys"]),
                "action_keys": list(train_cfg["action_keys"]),
                "obs_history_steps": 1,
                "predictions_path": str(pred_path),
                "decisions_path": str(decisions_path),
                "metrics_path": str(output_dir / "metrics.json"),
                "single_window_index": config.single_window_index,
                "limit_windows": config.limit_windows,
                "num_windows": int(len(metrics_rows)),
                "candidate_count_mean": 1.0,
                "candidate_count_max": 1.0,
                "candidate_count_min": 1.0,
                "runtime_seconds": float(metrics_summary["runtime_seconds"]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output_dir
