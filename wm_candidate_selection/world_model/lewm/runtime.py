"""LeWM rollout runtime, ported from the original project at 8496263."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import torch

from wm_candidate_selection.policy.guard.planner import (
    PlannerSearchConfig,
    cem_planner_action_chunks,
)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 1, 3, 1, 1)


@dataclass(frozen=True)
class LewmEpisodeIndexRow:
    episode_index: int
    task: str
    episode_id: str
    offset: int
    kept_frames: int
    source_frames: int
    source_frame_start: int
    source_frame_end_exclusive: int


@dataclass
class LewmPilotRuntime:
    model: Any
    export_dir: Path
    h5file: Any  # h5py.File kept open for the run lifetime, avoids per-window open/close
    action_mean: torch.Tensor
    action_std: torch.Tensor
    action_min: torch.Tensor
    action_max: torch.Tensor
    episode_rows: dict[tuple[str, str], LewmEpisodeIndexRow]
    device: torch.device


def neutral_seed_action_chunk(*, pred_len: int, action_dim: int) -> np.ndarray:
    if int(pred_len) <= 0:
        raise ValueError(f"pred_len must be positive, got {pred_len}")
    if int(action_dim) <= 0:
        raise ValueError(f"action_dim must be positive, got {action_dim}")
    return np.zeros((int(pred_len), int(action_dim)), dtype=np.float32)


def _ensure_import_path(pilot_manifest: dict[str, Any]) -> None:
    stable_repo_dir = pilot_manifest.get("stable_repo_dir")
    python_cache_dir = pilot_manifest.get("python_cache_dir")
    if stable_repo_dir:
        stable_repo_entry = str(stable_repo_dir)
        if stable_repo_entry not in sys.path:
            sys.path.insert(0, stable_repo_entry)
    if python_cache_dir:
        # Keep cached fallback deps available without shadowing the container's
        # native torch/torchvision build, which must stay version-aligned.
        cache_entry = str(python_cache_dir)
        if cache_entry not in sys.path:
            sys.path.append(cache_entry)


def _load_episode_rows(export_dir: Path) -> dict[tuple[str, str], LewmEpisodeIndexRow]:
    rows: dict[tuple[str, str], LewmEpisodeIndexRow] = {}
    with (export_dir / "episode_index.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            row = LewmEpisodeIndexRow(
                episode_index=int(payload["episode_index"]),
                task=str(payload["task"]),
                episode_id=str(payload["episode_id"]),
                offset=int(payload["offset"]),
                kept_frames=int(payload["kept_frames"]),
                source_frames=int(payload["source_frames"]),
                source_frame_start=int(payload.get("source_frame_start", 0)),
                source_frame_end_exclusive=int(
                    payload.get("source_frame_end_exclusive", payload["kept_frames"])
                ),
            )
            rows[(row.task, row.episode_id)] = row
    return rows


def _load_action_stats(
    export_dir: Path,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with h5py.File(export_dir / "episodes.h5", "r") as handle:
        action = np.asarray(handle["action"][:], dtype=np.float32)
    finite = np.isfinite(action).all(axis=1)
    action = action[finite]
    mean = torch.from_numpy(action.mean(axis=0, keepdims=True)).float()
    std = torch.from_numpy(action.std(axis=0, keepdims=True)).float()
    std = torch.clamp(std, min=1e-6)
    action_min = torch.from_numpy(action.min(axis=0, keepdims=True)).float()
    action_max = torch.from_numpy(action.max(axis=0, keepdims=True)).float()
    return mean, std, action_min, action_max


def _load_action_stats_npz(
    path: Path,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    payload = np.load(path)
    required = {"mean", "std", "minimum", "maximum"}
    missing = required.difference(payload.files)
    if missing:
        raise ValueError(f"LeWM action stats are missing fields: {sorted(missing)}")
    arrays = {key: np.asarray(payload[key], dtype=np.float32) for key in required}
    if any(array.shape != (1, 18) for array in arrays.values()):
        raise ValueError(
            f"Expected LeWM action stats shaped (1,18), got "
            f"{ {key: value.shape for key, value in arrays.items()} }"
        )
    if not all(np.all(np.isfinite(array)) for array in arrays.values()):
        raise ValueError("LeWM action stats contain non-finite values")
    if np.any(arrays["std"] < 1e-6):
        raise ValueError("LeWM action stats contain near-zero standard deviations")
    if np.any(arrays["minimum"] > arrays["maximum"]):
        raise ValueError("LeWM action bounds are inverted")
    return (
        torch.from_numpy(arrays["mean"]).float(),
        torch.from_numpy(arrays["std"]).float(),
        torch.from_numpy(arrays["minimum"]).float(),
        torch.from_numpy(arrays["maximum"]).float(),
    )


def _load_lewm_model(pilot_dir: Path) -> tuple[Any, torch.device]:
    pilot_manifest = json.loads((Path(pilot_dir) / "manifest.json").read_text(encoding="utf-8"))
    _ensure_import_path(pilot_manifest)
    import stable_worldmodel as swm

    object_paths = list(pilot_manifest.get("object_checkpoints", ()))
    if not object_paths:
        raise FileNotFoundError(
            f"No object checkpoints recorded in LeWM pilot manifest: {pilot_dir}"
        )
    object_path = Path(object_paths[-1])
    load_arg = (
        str(object_path)[: -len("_object.ckpt")]
        if object_path.name.endswith("_object.ckpt")
        else str(object_path)
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = swm.policy.AutoCostModel(load_arg).to(device).eval()
    return model, device


def load_lewm_runtime(
    *, pilot_dir: Path, export_dir: Path, training_export_dir: Path
) -> LewmPilotRuntime:
    """Load historical goal scoring with explicitly supplied training normalization.

    Evaluation pixels and training action statistics are separate inputs. Paths
    are supplied by the caller, with no machine-specific path rewriting.
    """
    model, device = _load_lewm_model(Path(pilot_dir))
    mean, std, action_min, action_max = _load_action_stats(Path(training_export_dir))
    return LewmPilotRuntime(
        model=model,
        export_dir=Path(export_dir),
        h5file=h5py.File(Path(export_dir) / "episodes.h5", "r"),
        action_mean=mean,
        action_std=std,
        action_min=action_min,
        action_max=action_max,
        episode_rows=_load_episode_rows(Path(export_dir)),
        device=device,
    )


def load_causal_lewm_runtime(
    *,
    pilot_dir: Path,
    export_dir: Path,
    action_stats_path: Path,
) -> LewmPilotRuntime:
    """Load LeWM with explicit training-only statistics; never infer from eval."""
    export_dir = Path(export_dir)
    for required in ("manifest.json", "episode_index.jsonl", "episodes.h5"):
        path = export_dir / required
        if not path.exists():
            raise FileNotFoundError(f"Missing causal LeWM export artifact: {path}")
    model, device = _load_lewm_model(Path(pilot_dir))
    mean, std, action_min, action_max = _load_action_stats_npz(Path(action_stats_path))
    return LewmPilotRuntime(
        model=model,
        export_dir=export_dir,
        h5file=h5py.File(export_dir / "episodes.h5", "r"),
        action_mean=mean,
        action_std=std,
        action_min=action_min,
        action_max=action_max,
        episode_rows=_load_episode_rows(export_dir),
        device=device,
    )


def align_window_to_export(
    runtime: LewmPilotRuntime,
    *,
    task: str,
    episode_id: str,
    t0: int,
    obs_len: int,
    pred_len: int,
) -> LewmEpisodeIndexRow | None:
    row = runtime.episode_rows.get((str(task), str(episode_id)))
    if row is None:
        return None
    if int(t0) < row.source_frame_start:
        return None
    rel_start = int(t0) - row.source_frame_start
    rel_end = rel_start + int(obs_len) + int(pred_len)
    if rel_end > row.kept_frames:
        return None
    return row


def _normalize_pixels(pixels: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(np.asarray(pixels, dtype=np.float32)).permute(0, 3, 1, 2) / 255.0
    tensor = tensor.unsqueeze(0)
    tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
    return tensor


def _normalize_actions(actions: np.ndarray, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    tensor = torch.from_numpy(np.asarray(actions, dtype=np.float32)).float()
    return ((tensor - mean) / std).unsqueeze(0)


def policy_state_chunks_to_action_deltas(
    candidate_chunks: Sequence[np.ndarray],
    *,
    current_state: np.ndarray,
) -> np.ndarray:
    """Convert absolute policy-state targets to LeWM per-step deltas."""
    chunks = np.stack(
        [np.asarray(chunk, dtype=np.float32) for chunk in candidate_chunks],
        axis=0,
    )
    state = np.asarray(current_state, dtype=np.float32).reshape(-1)
    if chunks.ndim != 3 or chunks.shape[-1] != state.shape[0]:
        raise ValueError(
            f"Candidate/state shape mismatch: candidates={chunks.shape}, state={state.shape}"
        )
    deltas = np.empty_like(chunks, dtype=np.float32)
    deltas[:, 0, :] = chunks[:, 0, :] - state.reshape(1, -1)
    if chunks.shape[1] > 1:
        deltas[:, 1:, :] = chunks[:, 1:, :] - chunks[:, :-1, :]
    if not np.all(np.isfinite(deltas)):
        raise ValueError("Converted LeWM action deltas contain non-finite values")
    return deltas


def rollout_history_only_candidates(
    runtime: LewmPilotRuntime,
    *,
    task: str,
    episode_id: str,
    t0: int,
    obs_len: int,
    pred_len: int,
    candidate_chunks: Sequence[np.ndarray],
) -> np.ndarray:
    """Predict terminal latents without reading a future/goal observation."""
    row = align_window_to_export(
        runtime,
        task=task,
        episode_id=episode_id,
        t0=t0,
        obs_len=obs_len,
        pred_len=pred_len,
    )
    if row is None:
        raise ValueError(f"Window {task}/{episode_id}/{t0} is not covered by the LeWM export")
    rel_start = int(t0) - row.source_frame_start
    history_start = row.offset + rel_start
    history_end = history_start + int(obs_len)
    history_pixels = np.asarray(runtime.h5file["pixels"][history_start:history_end])
    history_actions = np.asarray(
        runtime.h5file["action"][history_start:history_end],
        dtype=np.float32,
    )
    history_states = np.asarray(
        runtime.h5file["state"][history_start:history_end],
        dtype=np.float32,
    )
    candidates = policy_state_chunks_to_action_deltas(
        candidate_chunks,
        current_state=history_states[-1],
    )
    expected_shape = (int(pred_len), int(history_actions.shape[-1]))
    if candidates.ndim != 3 or tuple(candidates.shape[1:]) != expected_shape:
        raise ValueError(
            f"Expected candidate chunks (N,{expected_shape[0]},{expected_shape[1]}), "
            f"got {tuple(candidates.shape)}"
        )
    if not np.all(np.isfinite(candidates)):
        raise ValueError("LeWM candidates contain non-finite values")

    num_candidates = int(candidates.shape[0])
    normalized_history_actions = (
        torch.from_numpy(history_actions).float() - runtime.action_mean
    ) / runtime.action_std
    normalized_candidates = (
        torch.from_numpy(candidates).float() - runtime.action_mean
    ) / runtime.action_std
    action_sequence = torch.cat(
        [
            normalized_history_actions.unsqueeze(0).expand(num_candidates, -1, -1),
            normalized_candidates,
        ],
        dim=1,
    ).unsqueeze(0)
    info = {
        "pixels": _normalize_pixels(history_pixels).unsqueeze(1).to(runtime.device),
    }
    with torch.no_grad():
        result = runtime.model.rollout(
            info,
            action_sequence.to(runtime.device),
        )
    predicted = result.get("predicted_emb")
    if predicted is None:
        raise RuntimeError("LeWM rollout did not return predicted_emb")
    terminal = (
        predicted[:, :, -1, :]
        .detach()
        .cpu()
        .numpy()[0]
        .astype(
            np.float32,
            copy=False,
        )
    )
    if terminal.shape[0] != num_candidates or not np.all(np.isfinite(terminal)):
        raise RuntimeError("LeWM rollout returned invalid terminal latents")
    return terminal


def score_history_only_candidates(
    runtime: LewmPilotRuntime,
    *,
    task: str,
    episode_id: str,
    t0: int,
    obs_len: int,
    pred_len: int,
    candidate_chunks: Sequence[np.ndarray],
    support_latents: np.ndarray,
    support_weight: float = 0.25,
    action_ood_weight: float = 0.1,
    policy_deviation_weight: float = 0.05,
) -> dict[str, np.ndarray]:
    """Causal LeWM score: training support proximity plus action regularizers."""
    support = np.asarray(support_latents, dtype=np.float32)
    if support.ndim != 2 or support.shape[0] == 0 or not np.all(np.isfinite(support)):
        raise ValueError("A non-empty finite training-only LeWM support bank is required")
    chunks = np.stack(
        [np.asarray(chunk, dtype=np.float32) for chunk in candidate_chunks],
        axis=0,
    )
    row = align_window_to_export(
        runtime,
        task=task,
        episode_id=episode_id,
        t0=t0,
        obs_len=obs_len,
        pred_len=pred_len,
    )
    if row is None:
        raise ValueError(f"Window {task}/{episode_id}/{t0} is not covered by the LeWM export")
    history_start = row.offset + int(t0) - row.source_frame_start
    current_state = np.asarray(
        runtime.h5file["state"][history_start + int(obs_len) - 1],
        dtype=np.float32,
    )
    action_deltas = policy_state_chunks_to_action_deltas(
        candidate_chunks,
        current_state=current_state,
    )
    terminal = rollout_history_only_candidates(
        runtime,
        task=task,
        episode_id=episode_id,
        t0=t0,
        obs_len=obs_len,
        pred_len=pred_len,
        candidate_chunks=candidate_chunks,
    )
    if terminal.shape[1] != support.shape[1]:
        raise ValueError(
            f"LeWM latent dimension mismatch: predictions={terminal.shape[1]}, "
            f"support={support.shape[1]}"
        )
    support_distance = np.sqrt(
        np.min(np.sum((terminal[:, None, :] - support[None, :, :]) ** 2, axis=-1), axis=1)
    ).astype(np.float32)
    action_min = runtime.action_min.cpu().numpy().reshape(1, 1, -1)
    action_max = runtime.action_max.cpu().numpy().reshape(1, 1, -1)
    below = np.maximum(action_min - action_deltas, 0.0)
    above = np.maximum(action_deltas - action_max, 0.0)
    action_ood = np.mean((below + above) ** 2, axis=(1, 2)).astype(np.float32)
    policy_deviation = np.mean(
        (chunks - chunks[0:1]) ** 2,
        axis=(1, 2),
    ).astype(np.float32)
    scores = (
        -float(support_weight) * support_distance
        - float(action_ood_weight) * action_ood
        - float(policy_deviation_weight) * policy_deviation
    ).astype(np.float32)
    if not np.all(np.isfinite(scores)):
        raise RuntimeError("Causal LeWM scorer produced non-finite scores")
    return {
        "scores": scores,
        "support_penalty": support_distance,
        "action_penalty": action_ood,
        "policy_dev": policy_deviation,
        "terminal_latents": terminal,
    }


def score_export_window_candidates(
    runtime: LewmPilotRuntime,
    *,
    task: str,
    episode_id: str,
    t0: int,
    obs_len: int,
    pred_len: int,
    candidate_chunks: Sequence[np.ndarray],
    rollout_prefix_steps: int = 1,
    rollout_discount: float = 0.75,
) -> np.ndarray:
    row = align_window_to_export(
        runtime,
        task=str(task),
        episode_id=str(episode_id),
        t0=int(t0),
        obs_len=int(obs_len),
        pred_len=int(pred_len),
    )
    if row is None:
        raise ValueError(
            f"Window {task}/{episode_id}/{t0} is not covered by the current LeWM export"
        )
    rel_start = int(t0) - row.source_frame_start
    history_start = row.offset + rel_start
    history_end = history_start + int(obs_len)
    goal_index = history_start + int(obs_len) + int(pred_len) - 1

    history_pixels = np.asarray(runtime.h5file["pixels"][history_start:history_end])
    history_actions = np.asarray(
        runtime.h5file["action"][history_start:history_end], dtype=np.float32
    )
    goal_pixels = np.asarray(runtime.h5file["pixels"][goal_index : goal_index + 1])

    # Build tensors on CPU (cheap arithmetic), then move to the model device in one shot.
    device = runtime.device
    info_dict = {
        # LeWM get_cost expects a singleton sample axis before the time axis.
        "pixels": _normalize_pixels(history_pixels).unsqueeze(1).to(device),
        "goal": _normalize_pixels(goal_pixels).unsqueeze(1).to(device),
        "action": _normalize_actions(history_actions, runtime.action_mean, runtime.action_std)
        .unsqueeze(1)
        .to(device),
    }
    candidates = np.stack(
        [np.asarray(chunk, dtype=np.float32) for chunk in candidate_chunks], axis=0
    )
    candidates_t = (
        ((torch.from_numpy(candidates).float() - runtime.action_mean) / runtime.action_std)
        .unsqueeze(0)
        .to(device)
    )
    with torch.no_grad():
        cost = runtime.model.get_cost(info_dict, candidates_t)
        rollout_cost = cost.detach().cpu().numpy().reshape(-1).astype(np.float32, copy=False)
        prefix_steps = max(1, min(int(rollout_prefix_steps), int(pred_len)))
        if prefix_steps > 1:
            total_weight = 1.0
            step_weight = 1.0
            accum = rollout_cost.astype(np.float32, copy=True)
            for step in range(1, prefix_steps):
                step_weight *= float(rollout_discount)
                total_weight += step_weight
                keep_len = max(1, int(pred_len - step))
                prefix_chunks = candidates.copy()
                if keep_len < int(pred_len):
                    tail_value = prefix_chunks[:, keep_len - 1 : keep_len, :]
                    prefix_chunks[:, keep_len:, :] = tail_value
                prefix_t = (
                    (
                        (torch.from_numpy(prefix_chunks).float() - runtime.action_mean)
                        / runtime.action_std
                    )
                    .unsqueeze(0)
                    .to(device)
                )
                prefix_cost = runtime.model.get_cost(info_dict, prefix_t)
                accum += step_weight * prefix_cost.detach().cpu().numpy().reshape(-1).astype(
                    np.float32, copy=False
                )
            rollout_cost = (accum / max(total_weight, 1e-6)).astype(np.float32, copy=False)
    return rollout_cost


def plan_export_window_candidates(
    runtime: LewmPilotRuntime,
    *,
    task: str,
    episode_id: str,
    t0: int,
    obs_len: int,
    pred_len: int,
    base_chunk: np.ndarray,
    planner_config: PlannerSearchConfig,
    anchor_chunks: np.ndarray | None = None,
    window_id: str | None = None,
    deviation_penalty_weight: float = 0.0,
    support_consensus_chunk: np.ndarray | None = None,
    support_penalty_weight: float = 0.0,
    rollout_prefix_steps: int = 1,
    rollout_discount: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    base_chunk_arr = np.asarray(base_chunk, dtype=np.float32)
    support_chunk_arr = (
        None
        if support_consensus_chunk is None
        else np.asarray(support_consensus_chunk, dtype=np.float32)
    )

    def _score_batch(chunks: np.ndarray) -> np.ndarray:
        costs = score_export_window_candidates(
            runtime,
            task=task,
            episode_id=episode_id,
            t0=t0,
            obs_len=obs_len,
            pred_len=pred_len,
            candidate_chunks=[np.asarray(chunk, dtype=np.float32) for chunk in chunks],
            rollout_prefix_steps=rollout_prefix_steps,
            rollout_discount=rollout_discount,
        )
        adjusted = np.asarray(costs, dtype=np.float32).reshape(-1)
        if float(deviation_penalty_weight) > 0.0:
            diffs = np.asarray(chunks, dtype=np.float32) - base_chunk_arr.reshape(
                1, *base_chunk_arr.shape
            )
            penalties = np.mean(np.square(diffs), axis=(1, 2)).astype(np.float32, copy=False)
            adjusted = adjusted + float(deviation_penalty_weight) * penalties
        if support_chunk_arr is not None and float(support_penalty_weight) > 0.0:
            support_diffs = np.asarray(chunks, dtype=np.float32) - support_chunk_arr.reshape(
                1, *support_chunk_arr.shape
            )
            support_penalties = np.mean(np.square(support_diffs), axis=(1, 2)).astype(
                np.float32, copy=False
            )
            adjusted = adjusted + float(support_penalty_weight) * support_penalties
        return (-adjusted).reshape(-1)

    return cem_planner_action_chunks(
        base_chunk_arr,
        config=planner_config,
        score_batch_fn=_score_batch,
        anchor_chunks=anchor_chunks,
        window_id=window_id,
        lower_bound=np.repeat(
            runtime.action_min.cpu().numpy(), repeats=int(base_chunk_arr.shape[0]), axis=0
        ),
        upper_bound=np.repeat(
            runtime.action_max.cpu().numpy(), repeats=int(base_chunk_arr.shape[0]), axis=0
        ),
        scale_override=float(torch.mean(runtime.action_std).item()),
    )
