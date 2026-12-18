from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import h5py
import numpy as np
import torch

from wm_candidate_selection.data.pipeline import load_windows
from wm_candidate_selection.data.wm_extraction import (
    _ACTION_POSE_COUNT,
    _ALL_KEYS,
    _HAND_TIP_KEYS,
    _IMG_HEIGHT,
    _IMG_WIDTH,
    _dexwm_image_transform,
    _project_kp,
    _read_poses,
)
from wm_candidate_selection.evaluation.run_io import load_run_artifacts
from wm_candidate_selection.policy.guard.chunk_metrics import (
    aggregate_chunk_metrics,
    per_sample_chunk_metrics,
)
from wm_candidate_selection.policy.guard.selection_metrics import (
    baseline_selected_count as _baseline_selected_count,
)
from wm_candidate_selection.policy.shared.common import json_ready, resolve_ordered_window_ids
from wm_candidate_selection.policy.shared.constants import DEFAULT_ACTION_KEYS
from wm_candidate_selection.policy.shared.data import (
    IndexedPolicyDataConfig,
    future_action_chunk_from_window,
)
from wm_candidate_selection.policy.shared.transforms import action_state_to_tf
from wm_candidate_selection.utils.runtime_paths import (
    normalize_path_for_runtime as _resolve_data_path,
)
from wm_candidate_selection.world_model.dexwm.scorer import dexwm_flat_actions_from_policy_chunk
from wm_candidate_selection.world_model.dexwm.scorer import load_support_bank as _load_bank
from wm_candidate_selection.world_model.dexwm.scorer import (
    nearest_support_latents as _nearest_support_latents,
)
from wm_candidate_selection.world_model.dexwm.upstream_runtime import UpstreamDexWMRuntime
from wm_candidate_selection.world_model.evaluation_contract import (
    CONTRACT_REQUIRED_FIELDS,
    TRAINING_SUPPORT_ROLES,
    assert_disjoint_episode_sources,
    candidate_selection_contract_fields,
    run_provenance,
)
from wm_candidate_selection.world_model.evaluation_contract import file_sha256 as _file_sha256
from wm_candidate_selection.world_model.scorer_base import CAUSAL_ACCESS
from wm_candidate_selection.world_model.vjepa2_ac.guard_utils import load_diffusion_candidates

# DP-mode scoring encodes exactly one frame: the last frame of the observation window,
# t0 + obs_len - 1. Kept as constants so the causality fields in the manifest are read off
# the same values the extraction actually uses and cannot drift apart from it.
_DEXWM_OBS_LEN = 16
_DEXWM_PRED_LEN = 16
_DEXWM_OBSERVATION_FRAME_OFFSETS = (_DEXWM_OBS_LEN - 1,)


@dataclass(frozen=True)
class DexWMNativeEvalConfig:
    split: str
    baseline_run_dir: Path
    checkpoint_path: Path
    windows_pkl: Path
    output_root: Path
    bank_windows_pkl: Path | None = None
    bank_emb_dir: Path | None = None
    repo_dir: Path = Path("external/dexwm")
    device: str = "cuda"
    mode: str = "world_model"
    diffusion_candidates_run_dir: Path | None = None
    dp_branch: str | None = None
    retrieval_topk: int = 4
    support_windows_per_task: int = 256
    support_seed: int = 42
    support_task_scoped: bool = False
    support_split_role: str = "unspecified"
    allow_transductive_support: bool = False
    expected_candidate_count: int | None = None
    candidate_batch_size: int = 1
    limit_windows: int | None = None
    single_window_index: int | None = None
    window_ids_file: Path | None = None
    num_shards: int = 1
    shard_index: int = 0
    resume: bool = True


def run_dexwm_native_eval(config: DexWMNativeEvalConfig) -> Path:
    if str(config.mode) not in {"hybrid", "world_model"}:
        raise ValueError("DexWM native mode must be 'hybrid' or 'world_model'")
    dp_branch = None if config.dp_branch is None else str(config.dp_branch)
    if dp_branch is not None and dp_branch not in {"b2", "b3"}:
        raise ValueError(f"dp_branch must be 'b2' or 'b3', got {config.dp_branch}")
    if (config.diffusion_candidates_run_dir is None) != (dp_branch is None):
        raise ValueError("--diffusion-candidates-run-dir and --dp-branch must be provided together")
    if int(config.num_shards) < 1:
        raise ValueError(f"num_shards must be >= 1, got {config.num_shards}")
    if int(config.shard_index) < 0 or int(config.shard_index) >= int(config.num_shards):
        raise ValueError(
            f"shard_index must be in [0, {int(config.num_shards) - 1}], got {config.shard_index}"
        )
    if int(config.candidate_batch_size) < 1:
        raise ValueError(f"candidate_batch_size must be >= 1, got {config.candidate_batch_size}")
    if dp_branch is not None and str(config.support_split_role) not in {
        *TRAINING_SUPPORT_ROLES,
        "evaluation_transductive",
    }:
        raise ValueError(
            "Frozen-candidate DexWM evaluation requires an explicit "
            "--support-split-role of training_only or evaluation_transductive"
        )
    if (
        dp_branch is not None
        and str(config.support_split_role) == "evaluation_transductive"
        and not bool(config.allow_transductive_support)
    ):
        raise ValueError(
            "--support-split-role evaluation_transductive builds the support bank from the "
            "evaluation split, so each query can retrieve its own embedding. This is an "
            "exploratory configuration, not a primary result. Pass "
            "--allow-transductive-support to acknowledge it; the run is then stamped "
            "evaluation_role=exploratory_transductive and cannot pass the fair-evaluation "
            "contract."
        )
    started = time.time()
    baseline = load_run_artifacts(Path(config.baseline_run_dir))
    action_keys = tuple(str(k) for k in baseline.manifest.get("action_keys", DEFAULT_ACTION_KEYS))
    if action_keys != tuple(DEFAULT_ACTION_KEYS):
        raise ValueError(
            f"DexWM native adapter currently expects bimanual hand action keys, got {action_keys}"
        )

    eval_windows = _windows_by_id(load_windows(config.windows_pkl))
    is_dp_mode = dp_branch is not None
    bank_windows = None
    bank = None
    dp_candidates_by_window: dict[str, list[np.ndarray]] = {}
    if is_dp_mode:
        assert config.diffusion_candidates_run_dir is not None
        if config.bank_windows_pkl is None or config.bank_emb_dir is None:
            raise ValueError(
                "Causal DexWM DP evaluation requires --bank-windows-pkl and --bank-emb-dir "
                "from the matching training scale"
            )
        dp_candidates_by_window = load_diffusion_candidates(
            Path(config.diffusion_candidates_run_dir),
            expected_k=(
                None
                if config.expected_candidate_count is None
                else int(config.expected_candidate_count)
            ),
        )
        _pool_sizes = {len(v) for v in dp_candidates_by_window.values()}
        dp_pool_k = int(next(iter(_pool_sizes))) if len(_pool_sizes) == 1 else None
        bank_windows = _windows_by_id(load_windows(config.bank_windows_pkl))
        support_episode_overlap_count = (
            assert_disjoint_episode_sources(eval_windows.values(), bank_windows.values())
            if str(config.support_split_role) in TRAINING_SUPPORT_ROLES
            else None
        )
        bank = _load_bank(
            config.bank_emb_dir,
            bank_windows,
            per_task_limit=int(config.support_windows_per_task),
            seed=int(config.support_seed),
        )
    else:
        support_episode_overlap_count = None
        if config.bank_windows_pkl is None or config.bank_emb_dir is None:
            raise ValueError(
                "Retrieval DexWM native eval requires --bank-windows-pkl and --bank-emb-dir"
            )
        bank_windows = _windows_by_id(load_windows(config.bank_windows_pkl))
        bank = _load_bank(
            config.bank_emb_dir,
            bank_windows,
            per_task_limit=int(config.support_windows_per_task),
            seed=int(config.support_seed),
        )
    ordered_ids = resolve_ordered_window_ids(
        requested_ids=(
            _load_ids(config.window_ids_file) if config.window_ids_file is not None else None
        ),
        primary_ids=baseline.decisions_by_window.keys(),
        secondary_ids=(dp_candidates_by_window.keys() if is_dp_mode else eval_windows.keys()),
        limit_windows=config.limit_windows,
        single_window_index=config.single_window_index,
        item_label="single_window",
        missing_context="requested DexWM native windows",
    )
    if not ordered_ids:
        raise RuntimeError("No windows selected for DexWM native evaluation")
    ordered_ids = _apply_shard(
        ordered_ids, num_shards=int(config.num_shards), shard_index=int(config.shard_index)
    )
    if not ordered_ids:
        raise RuntimeError(
            "No windows assigned to shard "
            f"{int(config.shard_index)}/{int(config.num_shards)} for DexWM native evaluation"
        )

    runtime = UpstreamDexWMRuntime(
        checkpoint_path=config.checkpoint_path,
        repo_dir=config.repo_dir,
        device=config.device,
    )
    root_dir = _native_root_dir(config)
    if int(config.num_shards) > 1:
        output_dir = root_dir / "shards" / f"shard_{int(config.shard_index)}"
    elif is_dp_mode:
        output_dir = root_dir
    else:
        output_dir = root_dir / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output_dir.mkdir(parents=True, exist_ok=True)
    decisions_path = output_dir / "decisions.jsonl"
    progress_path = output_dir / "progress.jsonl"
    checkpoint_path = output_dir / "checkpoint.json"
    completed_decisions = _load_completed_decisions(decisions_path) if bool(config.resume) else []
    completed_ids = {
        str(row.get("window_id", ""))
        for row in completed_decisions
        if str(row.get("window_id", ""))
    }
    if completed_ids:
        ordered_ids = [wid for wid in ordered_ids if wid not in completed_ids]
    if not ordered_ids and checkpoint_path.exists():
        try:
            checkpoint_payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if str(checkpoint_payload.get("status", "")).lower() == "completed":
                return output_dir
        except Exception:
            pass

    data_cfg = IndexedPolicyDataConfig(
        windows_pkl=str(config.windows_pkl),
        observation_keys=action_keys,
        action_keys=action_keys,
        obs_len=_DEXWM_OBS_LEN,
        pred_len=_DEXWM_PRED_LEN,
    )
    decisions: list[dict[str, Any]] = []
    selected_counts: dict[str, int] = {}
    candidate_counts: list[int] = []
    if completed_decisions:
        decisions.extend(completed_decisions)
        for row in completed_decisions:
            source = str(row.get("selected_source", ""))
            if source:
                selected_counts[source] = selected_counts.get(source, 0) + 1
            candidate_counts.append(len(row.get("candidate_decompositions", [])))
    total_windows = len(decisions) + len(ordered_ids)

    with decisions_path.open("a", encoding="utf-8") as handle:
        for row_idx, window_id in enumerate(ordered_ids, start=1):
            window = eval_windows[str(window_id)]
            baseline_row = baseline.decisions_by_window[str(window_id)]
            act_chunk = np.asarray(baseline_row["act_action_chunk"], dtype=np.float32)
            target_chunk, target_tf = future_action_chunk_from_window(window, data_cfg)
            if is_dp_mode:
                frames, rel_t = extract_dexwm_observation_arrays(window)
                true_actions = None
            else:
                frames, true_actions, rel_t = extract_dexwm_window_arrays(window)
            patch_tokens = runtime.encode_frames(frames[None]).detach()

            candidates: list[tuple[str, str | None, np.ndarray, np.ndarray]] = []
            if is_dp_mode:
                dp_chunks = dp_candidates_by_window.get(str(window_id), [])
                if dp_pool_k is None or len(dp_chunks) != dp_pool_k:
                    raise RuntimeError(
                        f"Expected {dp_pool_k} DP candidates for {window_id}, got {len(dp_chunks)}"
                    )
                branch_chunks = dp_chunks if dp_branch == "b2" else dp_chunks[1:]
                source_offset = 0 if dp_branch == "b2" else 1
                act_chunk = np.asarray(dp_chunks[0], dtype=np.float32)
                for rank, chunk in enumerate(branch_chunks):
                    source_idx = source_offset + rank
                    chunk_arr = np.asarray(chunk, dtype=np.float32)
                    candidates.append(
                        (
                            f"diffusion_transformer_{source_idx}",
                            None,
                            chunk_arr,
                            dexwm_flat_actions_from_policy_chunk(chunk_arr),
                        )
                    )
            else:
                assert bank is not None and bank_windows is not None
                query_latent = (
                    patch_tokens[:, -1].mean(dim=1).detach().cpu().numpy()[0].astype(np.float32)
                )
                refs = _nearest_bank(
                    query_latent,
                    bank,
                    topk=int(config.retrieval_topk),
                    exclude_window_id=str(window_id),
                )
                if str(config.mode) == "hybrid":
                    candidates.append(
                        (
                            "act",
                            None,
                            act_chunk,
                            full_pose_actions_from_policy_chunk(window, act_chunk),
                        )
                    )
                for rank, ref in enumerate(refs):
                    ref_window = bankWindows_get(bank_windows, ref["window_id"])
                    ref_chunk, _ = future_action_chunk_from_window(ref_window, data_cfg)
                    _, ref_actions, _ = extract_dexwm_window_arrays(ref_window)
                    candidates.append(
                        (f"retrieval_{rank}", str(ref["window_id"]), ref_chunk, ref_actions)
                    )
            if not candidates:
                continue

            if is_dp_mode:
                assert bank is not None
                query_latent = (
                    patch_tokens[:, 0].mean(dim=1).detach().cpu().numpy()[0].astype(np.float32)
                )
                support_latents = _nearest_support_latents(
                    query_latent,
                    bank,
                    task=str(getattr(window, "task", "")),
                    topk=int(config.retrieval_topk),
                    task_scoped=bool(config.support_task_scoped),
                )
                candidate_actions = np.stack([row[3] for row in candidates], axis=0).astype(
                    np.float32, copy=False
                )
                score_batches: list[np.ndarray] = []
                for start in range(0, len(candidate_actions), int(config.candidate_batch_size)):
                    score_batches.append(
                        runtime.score_action_candidates(
                            patch_tokens,
                            candidate_actions[start : start + int(config.candidate_batch_size)],
                            rel_t.reshape(1, -1),
                            support_latents,
                            action_diff=True,
                        )
                    )
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                scores = np.concatenate(score_batches, axis=0).astype(np.float32, copy=False)
                costs = (-scores).astype(np.float32, copy=False)
            else:
                costs_list: list[float] = []
                for _, _, _, candidate_actions in candidates:
                    pred, goal, _, _, _ = runtime.forward_from_emb(
                        patch_tokens,
                        candidate_actions[None].astype(np.float32, copy=False),
                        rel_t.reshape(1, -1),
                    )
                    cost = ((pred[:, 1:] - goal[:, 1:]) ** 2).mean()
                    costs_list.append(float(cost.detach().cpu().item()))
                    del pred, goal, cost
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                costs = np.asarray(costs_list, dtype=np.float32)
                scores = (-costs).astype(np.float32)
            selected_idx = int(np.argmax(scores))
            selected_source, selected_ref, selected_chunk, _ = candidates[selected_idx]
            selected_counts[selected_source] = selected_counts.get(selected_source, 0) + 1
            candidate_counts.append(len(candidates))

            act_metrics = aggregate_chunk_metrics(
                per_sample_chunk_metrics(act_chunk, target_tf, action_keys=action_keys)
            )
            selected_metrics = aggregate_chunk_metrics(
                per_sample_chunk_metrics(selected_chunk, target_tf, action_keys=action_keys)
            )
            metrics = {
                "act_goal_l2": float(act_metrics["endpoint_translation_l2"]),
                "selected_goal_l2": float(selected_metrics["endpoint_translation_l2"]),
                "act_immediate_loss_total": float(act_metrics["translation_l2"]),
                "selected_immediate_loss_total": float(selected_metrics["translation_l2"]),
                "dexwm_selected_cost": float(costs[selected_idx]),
                "dexwm_true_action_cost": float(
                    -runtime.score_action_candidates(
                        patch_tokens,
                        dexwm_flat_actions_from_policy_chunk(target_chunk)[None],
                        rel_t.reshape(1, -1),
                        support_latents,
                        action_diff=True,
                    )[0]
                    if is_dp_mode
                    else _score_true_action(runtime, patch_tokens, true_actions, rel_t)
                ),
            }
            decision = {
                "window_id": str(window_id),
                "meta": {
                    "task": str(getattr(window, "task", "")),
                    "episode_id": str(getattr(window, "episode_id", "")),
                    "t0": int(getattr(window, "t0", 0)),
                },
                "selection_mode": _selection_mode(config),
                "selected_source": str(selected_source),
                "selected_reference_window_id": selected_ref,
                "act_rank": (
                    int(np.where(np.argsort(-scores) == 0)[0][0])
                    if (config.mode == "hybrid" or dp_branch == "b2")
                    else None
                ),
                "best_non_act_margin_over_act": (
                    float(np.max(scores[1:]) - scores[0])
                    if (config.mode == "hybrid" or dp_branch == "b2") and len(scores) > 1
                    else None
                ),
                "override_reason": (
                    "world_model_only_best_non_act"
                    if dp_branch == "b3"
                    else "dexwm_native_best_score"
                ),
                "scores": [float(x) for x in scores.tolist()],
                "candidate_decompositions": [
                    {
                        "source": source,
                        "candidate_index": int(source_offset + idx) if is_dp_mode else None,
                        "candidate_action_sha256": _array_sha256(chunk),
                        "reference_window_id": ref_id,
                        "dexwm_cost": float(costs[idx]),
                        "score": float(scores[idx]),
                    }
                    for idx, (source, ref_id, chunk, _) in enumerate(candidates)
                ],
                "metrics": metrics,
                "act_action_chunk": act_chunk.tolist(),
                "selected_action_chunk": np.asarray(selected_chunk, dtype=np.float32).tolist(),
            }
            handle.write(json.dumps(json_ready(decision)) + "\n")
            with progress_path.open("a", encoding="utf-8") as prog_handle:
                prog_handle.write(
                    json.dumps(json_ready({"window_id": str(window_id), "status": "done"})) + "\n"
                )
            checkpoint_payload = {
                "schema_version": "wm_candidate_selection.dexwm_native_checkpoint.v1",
                "status": "running",
                "split": str(config.split),
                "mode": str(config.mode),
                "shard_index": int(config.shard_index),
                "num_shards": int(config.num_shards),
                "num_processed": int(len(decisions)),
                "num_total": int(total_windows),
                "last_window_id": str(window_id),
                "updated_at": datetime.now().isoformat(),
            }
            checkpoint_path.write_text(
                json.dumps(json_ready(checkpoint_payload), indent=2), encoding="utf-8"
            )
            decisions.append(decision)
            if row_idx % 100 == 0:
                print(f"[dexwm-native] {row_idx}/{len(ordered_ids)} windows", flush=True)

    if not decisions:
        raise RuntimeError("DexWM native evaluation produced no decisions")

    metrics_summary = _summarize(decisions)
    metrics_summary.update(
        {
            "num_windows": len(decisions),
            "act_selected_rate": float(
                _baseline_selected_count(selected_counts) / max(1, len(decisions))
            ),
            "non_act_selected_rate": float(
                1.0 - _baseline_selected_count(selected_counts) / max(1, len(decisions))
            ),
            "candidate_count_mean": float(np.mean(candidate_counts)),
            "candidate_count_max": int(max(candidate_counts)),
            "candidate_count_min": int(min(candidate_counts)),
            "selected_counts": {str(k): int(v) for k, v in sorted(selected_counts.items())},
            "runtime_seconds": float(time.time() - started),
            "policy_family": str(
                baseline.metrics.get("policy_family", baseline.manifest.get("policy_family", "act"))
            ),
            "wm_family": "dexwm_native",
            "selection_mode": _selection_mode(config),
            "num_shards": int(config.num_shards),
            "shard_index": int(config.shard_index),
            "num_processed": int(len(decisions)),
        }
    )
    manifest = {
        "schema_version": "wm_candidate_selection.policy_guard_manifest.v3",
        **run_provenance(
            runner_family="wm_candidate_selection.dexwm_native_eval",
            seed=int(config.support_seed),
        ),
        "k": (dp_pool_k if is_dp_mode else None),
        "pipeline_name": _pipeline_name(config),
        "policy_family": metrics_summary["policy_family"],
        "wm_family": "dexwm_native",
        "selection_mode": _selection_mode(config),
        "controller_family": "policy_plus_world_model"
        if _policy_branch(config) == "2"
        else "world_model_only",
        "policy_branch": _policy_branch(config),
        "action_keys": list(action_keys),
        "num_windows": len(decisions),
        "candidate_count_mean": metrics_summary["candidate_count_mean"],
        "decisions_path": str(output_dir / "decisions.jsonl"),
        "metrics_path": str(output_dir / "metrics.json"),
        "model_checkpoint_path": str(config.checkpoint_path),
        "windows_pkl": str(config.windows_pkl),
        "bank_windows_pkl": (
            None if config.bank_windows_pkl is None else str(config.bank_windows_pkl)
        ),
        "bank_emb_dir": (None if config.bank_emb_dir is None else str(config.bank_emb_dir)),
        "split": str(config.split),
        "candidate_source": _candidate_source(config),
        "evaluation_mode": _evaluation_mode(config),
        "dexwm_action_adapter": _action_adapter_label(config),
        "diffusion_candidates_run_dir": (
            None
            if config.diffusion_candidates_run_dir is None
            else str(config.diffusion_candidates_run_dir)
        ),
        "candidate_scoring_objective": (
            (
                "negative_nearest_training_support_l2"
                if str(config.support_split_role) in TRAINING_SUPPORT_ROLES
                else "negative_nearest_transductive_evaluation_support_l2"
            )
            if is_dp_mode
            else "oracle_future_patch_mse"
        ),
        "support_role": str(config.support_split_role) if is_dp_mode else "model_native_retrieval",
        "support_information_access": (
            "training_split_only"
            if is_dp_mode and str(config.support_split_role) in TRAINING_SUPPORT_ROLES
            else ("evaluation_transductive" if is_dp_mode else None)
        ),
        "evaluation_role": (
            "exploratory_transductive"
            if is_dp_mode and str(config.support_split_role) == "evaluation_transductive"
            else "primary"
        ),
        # The contract block, built by the shared emitter so this runner cannot drift
        # from the V-JEPA2 + action head one again. It has no goal, no task conditioning and no
        # policy-deviation term, so several of these are constants of the scoring design.
        **_dexwm_contract_fields(
            config,
            dp_branch=dp_branch,
            k=dp_pool_k,
            overlap=support_episode_overlap_count,
        ),
        "support_windows_per_task": int(config.support_windows_per_task),
        "support_seed": int(config.support_seed),
        "retrieval_topk": int(config.retrieval_topk),
        "support_task_scoped": bool(config.support_task_scoped),
        "support_construction_order": (
            "numpy_default_rng_seed_shuffle_then_first_per_task_cap_then_"
            + ("task_scoped_retrieval" if config.support_task_scoped else "global_retrieval")
        ),
        "support_candidate_distance": "squared_l2_in_dinov2_mean_patch_latent",
        "diffusion_candidates_sha256": (
            _file_sha256(Path(config.diffusion_candidates_run_dir) / "candidates.jsonl")
            if is_dp_mode and config.diffusion_candidates_run_dir is not None
            else None
        ),
        "model_checkpoint_sha256": _file_sha256(Path(config.checkpoint_path)),
        "candidate_selection_uses_future_frames": False if is_dp_mode else True,
        "candidate_selection_uses_target_actions": False,
        "candidate_batch_size": int(config.candidate_batch_size),
        "valid_for_generic_policy_guard": False if not is_dp_mode else None,
        "num_shards": int(config.num_shards),
        "shard_index": int(config.shard_index),
        "checkpoint_path": str(checkpoint_path),
    }
    if is_dp_mode:
        manifest.pop("valid_for_generic_policy_guard", None)
    (output_dir / "metrics.json").write_text(
        json.dumps(json_ready(metrics_summary), indent=2), encoding="utf-8"
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(json_ready(manifest), indent=2), encoding="utf-8"
    )
    checkpoint_payload = {
        "schema_version": "wm_candidate_selection.dexwm_native_checkpoint.v1",
        "status": "completed",
        "split": str(config.split),
        "mode": str(config.mode),
        "shard_index": int(config.shard_index),
        "num_shards": int(config.num_shards),
        "num_processed": int(len(decisions)),
        "num_total": int(total_windows),
        "completed_window_ids": [str(decision["window_id"]) for decision in decisions],
        "updated_at": datetime.now().isoformat(),
    }
    checkpoint_path.write_text(
        json.dumps(json_ready(checkpoint_payload), indent=2), encoding="utf-8"
    )
    if int(config.num_shards) > 1:
        (output_dir / "progress.json").write_text(
            json.dumps(
                json_ready(
                    {
                        "schema_version": "wm_candidate_selection.dexwm_native_progress.v1",
                        "status": "completed",
                        "split": str(config.split),
                        "mode": str(config.mode),
                        "num_shards": int(config.num_shards),
                        "shard_index": int(config.shard_index),
                        "num_processed": int(len(decisions)),
                        "num_total": int(total_windows),
                        "updated_at": datetime.now().isoformat(),
                    }
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
    return output_dir


def merge_dexwm_native_shards(
    *,
    output_root: Path,
    split: str,
    mode: str,
    num_shards: int,
    dp_branch: str | None = None,
    remove_shards: bool = False,
) -> Path:
    if str(mode) not in {"hybrid", "world_model"}:
        raise ValueError("DexWM native mode must be 'hybrid' or 'world_model'")
    if dp_branch is not None and str(dp_branch) not in {"b2", "b3"}:
        raise ValueError(f"dp_branch must be 'b2' or 'b3', got {dp_branch}")
    if int(num_shards) < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")

    root_dir = _native_root_dir(
        DexWMNativeEvalConfig(
            split=str(split),
            baseline_run_dir=Path("."),
            checkpoint_path=Path("."),
            windows_pkl=Path("."),
            output_root=Path(output_root),
            mode=str(mode),
            dp_branch=(None if dp_branch is None else str(dp_branch)),
            diffusion_candidates_run_dir=(Path(".") if dp_branch is not None else None),
        )
    )
    shard_dirs = [root_dir / "shards" / f"shard_{idx}" for idx in range(int(num_shards))]
    decisions: list[dict[str, Any]] = []
    selected_counts: dict[str, int] = {}
    candidate_counts: list[int] = []
    runtime_seconds = 0.0

    for shard_dir in shard_dirs:
        checkpoint_path = shard_dir / "checkpoint.json"
        decisions_path = shard_dir / "decisions.jsonl"
        metrics_path = shard_dir / "metrics.json"
        manifest_path = shard_dir / "manifest.json"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing shard checkpoint: {checkpoint_path}")
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if str(checkpoint.get("status", "")).lower() != "completed":
            raise ValueError(f"Shard not complete: {checkpoint_path}")
        if not decisions_path.exists() or not metrics_path.exists() or not manifest_path.exists():
            raise FileNotFoundError(f"Missing shard artifacts in {shard_dir}")
        shard_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        runtime_seconds += float(shard_metrics.get("runtime_seconds", 0.0))
        with decisions_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                decisions.append(row)
                source = str(row.get("selected_source", ""))
                if source:
                    selected_counts[source] = selected_counts.get(source, 0) + 1
                candidate_counts.append(len(row.get("candidate_decompositions", [])))

    if not decisions:
        raise RuntimeError("No shard decisions found to merge")

    decisions.sort(
        key=lambda row: (
            str(row.get("meta", {}).get("episode_id", "")),
            int(row.get("meta", {}).get("t0", 0)),
            str(row.get("window_id", "")),
        )
    )
    root_dir.mkdir(parents=True, exist_ok=True)
    decisions_path = root_dir / "decisions.jsonl"
    with decisions_path.open("w", encoding="utf-8") as handle:
        for row in decisions:
            handle.write(json.dumps(json_ready(row)) + "\n")

    metrics_summary = _summarize(decisions)
    first_manifest = json.loads((shard_dirs[0] / "manifest.json").read_text(encoding="utf-8"))
    policy_family = str(first_manifest.get("policy_family", "act"))
    action_keys = list(first_manifest.get("action_keys", DEFAULT_ACTION_KEYS))
    for shard_dir in shard_dirs[1:]:
        shard_manifest = json.loads((shard_dir / "manifest.json").read_text(encoding="utf-8"))
        if list(shard_manifest.get("action_keys", DEFAULT_ACTION_KEYS)) != action_keys:
            raise ValueError(f"Action key mismatch across DexWM shards: {shard_dir}")
    metrics_summary.update(
        {
            "num_windows": len(decisions),
            "act_selected_rate": float(
                _baseline_selected_count(selected_counts) / max(1, len(decisions))
            ),
            "non_act_selected_rate": float(
                1.0 - _baseline_selected_count(selected_counts) / max(1, len(decisions))
            ),
            "candidate_count_mean": float(np.mean(candidate_counts)),
            "candidate_count_max": int(max(candidate_counts)),
            "candidate_count_min": int(min(candidate_counts)),
            "selected_counts": {str(k): int(v) for k, v in sorted(selected_counts.items())},
            "runtime_seconds": float(runtime_seconds),
            "policy_family": policy_family,
            "wm_family": "dexwm_native",
            "selection_mode": _selection_mode_from_parts(str(mode), dp_branch),
            "num_shards": int(num_shards),
        }
    )
    manifest = {
        "schema_version": "wm_candidate_selection.policy_guard_manifest.v3",
        "pipeline_name": _pipeline_name_from_parts(str(mode), dp_branch),
        "wm_family": "dexwm_native",
        "policy_family": policy_family,
        "selection_mode": _selection_mode_from_parts(str(mode), dp_branch),
        "controller_family": "policy_plus_world_model"
        if _policy_branch_from_parts(str(mode), dp_branch) == "2"
        else "world_model_only",
        "policy_branch": _policy_branch_from_parts(str(mode), dp_branch),
        "action_keys": action_keys,
        "num_windows": len(decisions),
        "candidate_count_mean": metrics_summary["candidate_count_mean"],
        "num_shards": int(num_shards),
        "shard_dirs": [str(path) for path in shard_dirs],
        "decisions_path": str(decisions_path),
        "metrics_path": str(root_dir / "metrics.json"),
        "manifest_path": str(root_dir / "manifest.json"),
        "checkpoint_path": str(root_dir / "checkpoint.json"),
        "candidate_source": _candidate_source_from_parts(dp_branch),
        "evaluation_mode": _evaluation_mode_from_parts(dp_branch),
        "model_checkpoint_path": first_manifest.get("model_checkpoint_path"),
        "windows_pkl": first_manifest.get("windows_pkl"),
        "bank_windows_pkl": first_manifest.get("bank_windows_pkl"),
        "bank_emb_dir": first_manifest.get("bank_emb_dir"),
        "diffusion_candidates_run_dir": first_manifest.get("diffusion_candidates_run_dir"),
        "candidate_scoring_objective": first_manifest.get("candidate_scoring_objective"),
        "support_role": first_manifest.get("support_role"),
        "support_information_access": first_manifest.get("support_information_access"),
        # Carried wholesale from the constant list, so a field added to the contract
        # reaches the merged manifest without anyone remembering to extend this.
        **{
            key: first_manifest.get(key)
            for key in (*CONTRACT_REQUIRED_FIELDS, "b3_eligibility", "evaluation_role")
        },
        "support_windows_per_task": first_manifest.get("support_windows_per_task"),
        "support_seed": first_manifest.get("support_seed"),
        "retrieval_topk": first_manifest.get("retrieval_topk"),
        "support_task_scoped": first_manifest.get("support_task_scoped"),
        "support_construction_order": first_manifest.get("support_construction_order"),
        "support_candidate_distance": first_manifest.get("support_candidate_distance"),
        "diffusion_candidates_sha256": first_manifest.get("diffusion_candidates_sha256"),
        "model_checkpoint_sha256": first_manifest.get("model_checkpoint_sha256"),
        "candidate_selection_uses_future_frames": first_manifest.get(
            "candidate_selection_uses_future_frames"
        ),
        "candidate_selection_uses_target_actions": first_manifest.get(
            "candidate_selection_uses_target_actions"
        ),
        "candidate_batch_size": first_manifest.get("candidate_batch_size"),
        "valid_for_generic_policy_guard": False if dp_branch is None else None,
    }
    if dp_branch is not None:
        manifest.pop("valid_for_generic_policy_guard", None)
    progress = {
        "schema_version": "wm_candidate_selection.dexwm_native_progress.v1",
        "status": "completed",
        "split": str(split),
        "mode": str(mode),
        "num_shards": int(num_shards),
        "num_processed": len(decisions),
        "num_total": len(decisions),
        "updated_at": datetime.now().isoformat(),
    }
    checkpoint = {
        "schema_version": "wm_candidate_selection.dexwm_native_checkpoint.v1",
        "status": "completed",
        "split": str(split),
        "mode": str(mode),
        "num_shards": int(num_shards),
        "num_processed": len(decisions),
        "num_total": len(decisions),
        "updated_at": datetime.now().isoformat(),
    }
    (root_dir / "metrics.json").write_text(
        json.dumps(json_ready(metrics_summary), indent=2), encoding="utf-8"
    )
    (root_dir / "manifest.json").write_text(
        json.dumps(json_ready(manifest), indent=2), encoding="utf-8"
    )
    (root_dir / "progress.json").write_text(
        json.dumps(json_ready(progress), indent=2), encoding="utf-8"
    )
    (root_dir / "checkpoint.json").write_text(
        json.dumps(json_ready(checkpoint), indent=2), encoding="utf-8"
    )

    if remove_shards:
        import shutil

        for shard_dir in shard_dirs:
            shutil.rmtree(shard_dir, ignore_errors=True)

    return root_dir


def _native_root_dir(config: DexWMNativeEvalConfig) -> Path:
    if config.dp_branch is not None:
        name = (
            "dexwm_native_diffusion_b2"
            if str(config.dp_branch) == "b2"
            else "dexwm_native_diffusion_b3"
        )
    else:
        name = "dexwm_native_hybrid" if str(config.mode) == "hybrid" else "dexwm_native_world_model"
    return Path(config.output_root) / str(config.split) / name


def _policy_branch(config: DexWMNativeEvalConfig) -> str:
    return _policy_branch_from_parts(str(config.mode), config.dp_branch)


def _policy_branch_from_parts(mode: str, dp_branch: str | None) -> str:
    if dp_branch is not None:
        return "2" if str(dp_branch) == "b2" else "3"
    return "2" if str(mode) == "hybrid" else "3"


def _selection_mode(config: DexWMNativeEvalConfig) -> str:
    return _selection_mode_from_parts(str(config.mode), config.dp_branch)


def _selection_mode_from_parts(mode: str, dp_branch: str | None) -> str:
    if dp_branch == "b2":
        return "best_score"
    if dp_branch == "b3":
        return "world_model_only"
    return str(mode)


def _dexwm_contract_fields(
    config: DexWMNativeEvalConfig,
    *,
    dp_branch: str | None,
    k: int | None,
    overlap: int | None,
) -> dict[str, Any]:
    """The shared contract block, or explicit nulls outside frozen-candidate mode.

    Retrieval mode scores against the true future patches, so it is oracle-conditioned
    and deliberately not a candidate for the frozen-candidate contract.
    """
    if dp_branch is None or k is None:
        return {field: None for field in CONTRACT_REQUIRED_FIELDS} | {
            "b3_eligibility": None,
            "candidate_source": _candidate_source(config),
            "selection_mode": _selection_mode(config),
            "candidate_selection_uses_future_frames": True,
            "candidate_selection_uses_target_actions": False,
        }
    return candidate_selection_contract_fields(
        branch=str(dp_branch),
        k=int(k),
        b3_eligibility="exclude_policy_baseline",
        candidate_source=_candidate_source(config),
        selection_mode=_selection_mode(config),
        # Encodes one frame at t0 + obs_len - 1 and no goal: causal.
        access=CAUSAL_ACCESS,
        support_split_role=str(config.support_split_role),
        support_evaluation_episode_overlap_count=overlap,
        retrieval_scope=("task" if config.support_task_scoped else "global"),
        task_label_used_for_retrieval=bool(config.support_task_scoped),
        # No policy-deviation term exists in this scorer.
        policy_deviation_weight=0.0,
        obs_len=_DEXWM_OBS_LEN,
        pred_len=_DEXWM_PRED_LEN,
        observation_frame_offsets=_DEXWM_OBSERVATION_FRAME_OFFSETS,
    )


def _dexwm_eligible_indices(dp_branch: str | None, k: int | None) -> list[int] | None:
    """Frozen-pool indices the argmax ranges over.

    B2 ranks all K. B3 drops index 0 from the pool it builds (`dp_chunks[1:]`), which is
    `exclude_policy_baseline` in the contract's vocabulary. The reported baseline is
    candidate 0 in both branches, so B3 stays a paired comparison against B1.
    """
    if dp_branch is None or k is None:
        return None
    return list(range(k)) if dp_branch == "b2" else list(range(1, int(k)))


def _candidate_source(config: DexWMNativeEvalConfig) -> str:
    return _candidate_source_from_parts(config.dp_branch)


def _candidate_source_from_parts(dp_branch: str | None) -> str:
    return "diffusion_frozen" if dp_branch is not None else "dexwm_native_retrieval"


def _pipeline_name(config: DexWMNativeEvalConfig) -> str:
    return _pipeline_name_from_parts(str(config.mode), config.dp_branch)


def _pipeline_name_from_parts(mode: str, dp_branch: str | None) -> str:
    if dp_branch is not None:
        return "benchmark Native DexWM DP Frozen Candidates"
    return "benchmark Native DexWM Retrieval"


def _evaluation_mode(config: DexWMNativeEvalConfig) -> str:
    return _evaluation_mode_from_parts(config.dp_branch)


def _evaluation_mode_from_parts(dp_branch: str | None) -> str:
    if dp_branch is not None:
        return "causal_dexwm_observation_only_diffusion_frozen_reranking"
    return "native_dexwm_patch_token_oracle_future_reranking"


def _action_adapter_label(config: DexWMNativeEvalConfig) -> str:
    if config.dp_branch is not None:
        return "diffusion_wrist_se3_subsample_16_to_8"
    if config.mode == "hybrid":
        return "policy_wrist_to_full_pose_approx_for_act_candidate; retrieval "
        "candidates use full EgoDex pose actions"
    return "retrieval candidates use full EgoDex pose actions"


def _summarize(decisions: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    keys = [
        "act_goal_l2",
        "selected_goal_l2",
        "act_immediate_loss_total",
        "selected_immediate_loss_total",
        "dexwm_selected_cost",
        "dexwm_true_action_cost",
    ]
    return {key: float(np.mean([float(row["metrics"][key]) for row in decisions])) for key in keys}


def _windows_by_id(windows: Sequence[Any]) -> dict[str, Any]:
    remapped = []
    for row in windows:
        hdf5_path = _resolve_data_path(Path(row.hdf5_path))
        mp4_path = _resolve_data_path(Path(row.mp4_path))
        if hdf5_path != Path(row.hdf5_path) or mp4_path != Path(row.mp4_path):
            try:
                row = dataclass_replace(row, hdf5_path=hdf5_path, mp4_path=mp4_path)
            except Exception:
                setattr(row, "hdf5_path", hdf5_path)
                setattr(row, "mp4_path", mp4_path)
        remapped.append(row)
    return {f"{row.task}/{row.episode_id}/{int(row.t0)}": row for row in remapped}


def _load_ids(path: Path | None) -> list[str] | None:
    if path is None:
        return None
    return [
        line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _load_completed_decisions(decisions_path: Path) -> list[dict[str, Any]]:
    if not decisions_path.exists():
        return []
    decisions: list[dict[str, Any]] = []
    with decisions_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                decisions.append(row)
    return decisions


def _apply_shard(ids: Sequence[str], *, num_shards: int, shard_index: int) -> list[str]:
    if int(num_shards) <= 1:
        return list(ids)
    return [wid for idx, wid in enumerate(ids) if idx % int(num_shards) == int(shard_index)]


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value, dtype=np.float32))
    return hashlib.sha256(array.tobytes()).hexdigest()


def _nearest_bank(
    query: np.ndarray, bank: Mapping[str, Any], *, topk: int, exclude_window_id: str
) -> list[dict[str, Any]]:
    emb = np.asarray(bank["emb"], dtype=np.float32)
    ids = list(bank["ids"])
    diff = emb - query.reshape(1, -1)
    dist = np.sqrt(np.square(diff).sum(axis=1))
    order = np.argsort(dist)
    out: list[dict[str, Any]] = []
    for idx in order:
        wid = str(ids[int(idx)])
        if wid == str(exclude_window_id):
            continue
        out.append({"window_id": wid, "distance": float(dist[int(idx)])})
        if len(out) >= int(topk):
            break
    return out


def bankWindows_get(windows_by_id: Mapping[str, Any], window_id: str) -> Any:
    try:
        return windows_by_id[str(window_id)]
    except KeyError as exc:
        raise KeyError(f"DexWM bank window missing from windows index: {window_id}") from exc


def _dexwm_indices(
    window: Any, *, obs_len: int = 16, pred_len: int = 16, steps: int = 8
) -> np.ndarray:
    current = int(window.t0) + int(obs_len) - 1
    future = np.rint(
        np.linspace(
            int(window.t0) + int(obs_len),
            int(window.t0) + int(obs_len) + int(pred_len) - 1,
            int(steps),
        )
    ).astype(np.int32)
    return np.concatenate([np.asarray([current], dtype=np.int32), future], axis=0)


def extract_dexwm_window_arrays(window: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.clip(_dexwm_indices(window), 0, int(window.T) - 1)
    frames = _read_frames(Path(window.mp4_path), indices)
    actions, uv_kps, valid_kp = _read_actions(Path(window.hdf5_path), indices)
    _ = uv_kps, valid_kp
    rel_t = (indices[1:] - indices[:-1]).astype(np.int32)
    return frames, actions, rel_t


def extract_dexwm_observation_arrays(
    window: Any, *, obs_len: int = _DEXWM_OBS_LEN
) -> tuple[np.ndarray, np.ndarray]:
    current = int(window.t0) + int(obs_len) - 1
    frame = _read_frames(Path(window.mp4_path), np.asarray([current], dtype=np.int32))
    rel_t = np.diff(_dexwm_indices(window, obs_len=obs_len)).astype(np.int32)
    return frame, rel_t


def _read_frames(mp4_path: Path, indices: np.ndarray) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {mp4_path}")
    frames = np.zeros((len(indices), _IMG_HEIGHT, _IMG_WIDTH, 3), dtype=np.uint8)
    for out_idx, frame_idx in enumerate(indices.tolist()):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()
        if ok:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames[out_idx] = _dexwm_image_transform(frame, 224)
    cap.release()
    return frames


def _read_actions(
    hdf5_path: Path, indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    steps = len(indices) - 1
    actions = np.zeros((steps, _ACTION_POSE_COUNT, 3), dtype=np.float32)
    uv_kps = np.zeros((steps, len(_HAND_TIP_KEYS), 2), dtype=np.float32)
    valid_kp = np.zeros((steps, len(_HAND_TIP_KEYS)), dtype=np.float32)
    with h5py.File(hdf5_path, "r") as ann:
        ref_cam_ext = np.linalg.inv(
            np.asarray(ann["transforms"]["camera"][int(indices[0])], dtype=np.float64)
        )
        for step in range(steps):
            curr_idx = int(indices[step])
            next_idx = int(indices[step + 1])
            curr_poses = _read_poses(ann, curr_idx, ref_cam_ext)
            next_poses = _read_poses(ann, next_idx, ref_cam_ext)
            actions[step] = np.concatenate([curr_poses, next_poses], axis=0)
            cam_curr_ext = np.linalg.inv(
                np.asarray(ann["transforms"]["camera"][next_idx], dtype=np.float64)
            )
            for k, key in enumerate(_HAND_TIP_KEYS):
                pos = np.asarray(ann["transforms"][key][next_idx], dtype=np.float64)[:3, 3]
                u, v = _project_kp(pos, cam_curr_ext)
                uv_kps[step, k] = [u, v]
                valid_kp[step, k] = float(0 < u < _IMG_WIDTH and 0 < v < _IMG_HEIGHT)
    return actions, uv_kps, valid_kp


def full_pose_actions_from_policy_chunk(window: Any, action_chunk: np.ndarray) -> np.ndarray:
    indices = np.clip(_dexwm_indices(window), 0, int(window.T) - 1)
    action_tensor = torch.from_numpy(np.asarray(action_chunk, dtype=np.float32))
    action_tf = (
        action_state_to_tf(action_tensor, num_keys=len(DEFAULT_ACTION_KEYS)).detach().cpu().numpy()
    )
    sampled = np.rint(np.linspace(0, action_tf.shape[0] - 1, 8)).astype(np.int32)
    actions, _, _ = _read_actions(Path(window.hdf5_path), indices)
    with h5py.File(window.hdf5_path, "r") as ann:
        ref_cam_ext = np.linalg.inv(
            np.asarray(ann["transforms"]["camera"][int(indices[0])], dtype=np.float64)
        )
        for step, policy_idx in enumerate(sampled.tolist()):
            next_poses = actions[step, _ACTION_POSE_COUNT // 2 :].copy()
            for key_idx, hand_slot in ((0, 0), (len(_ALL_KEYS) // 2, 1)):
                pos_world = np.append(action_tf[policy_idx, hand_slot, :3, 3], 1.0)
                next_poses[key_idx] = (ref_cam_ext @ pos_world)[:3]
            actions[step, _ACTION_POSE_COUNT // 2 :] = next_poses
    return actions.astype(np.float32, copy=False)


def _score_true_action(
    runtime: UpstreamDexWMRuntime, patch_tokens: Any, true_actions: np.ndarray, rel_t: np.ndarray
) -> float:
    pred, goal, _, _, _ = runtime.forward_from_emb(
        patch_tokens, true_actions[None], rel_t.reshape(1, -1)
    )
    cost = ((pred[:, 1:] - goal[:, 1:]) ** 2).mean()
    return float(cost.detach().cpu().item())
