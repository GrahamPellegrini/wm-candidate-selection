from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable

import numpy as np

ScoreBatchFn = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class PlannerSearchConfig:
    parameterization: str = "basis_groups"
    num_samples: int = 64
    iterations: int = 3
    elite_fraction: float = 0.25
    return_topk: int = 4
    noise_scale: float = 0.05
    min_std_scale: float = 0.02
    std_decay: float = 0.7
    basis_rank: int = 4
    seed: int = 42

    def validate(self) -> None:
        if str(self.parameterization) not in {"raw_chunk", "basis_groups", "support_mix"}:
            raise ValueError(
                f"planner parameterization must be raw_chunk|basis_groups|support_mix, got {self.parameterization}"  # noqa: E501
            )
        if int(self.num_samples) < 0:
            raise ValueError(f"planner num_samples must be non-negative, got {self.num_samples}")
        if int(self.iterations) < 0:
            raise ValueError(f"planner iterations must be non-negative, got {self.iterations}")
        if int(self.return_topk) < 0:
            raise ValueError(f"planner return_topk must be non-negative, got {self.return_topk}")
        if int(self.basis_rank) <= 0:
            raise ValueError(f"planner basis_rank must be positive, got {self.basis_rank}")
        if not (0.0 < float(self.elite_fraction) <= 1.0):
            raise ValueError(f"planner elite_fraction must be in (0, 1], got {self.elite_fraction}")
        if float(self.noise_scale) < 0.0:
            raise ValueError(f"planner noise_scale must be non-negative, got {self.noise_scale}")
        if float(self.min_std_scale) < 0.0:
            raise ValueError(
                f"planner min_std_scale must be non-negative, got {self.min_std_scale}"
            )
        if not (0.0 < float(self.std_decay) <= 1.0):
            raise ValueError(f"planner std_decay must be in (0, 1], got {self.std_decay}")


def planner_search_config_from_values(
    *,
    parameterization: str,
    num_samples: int,
    iterations: int,
    elite_fraction: float,
    return_topk: int,
    noise_scale: float,
    min_std_scale: float,
    std_decay: float,
    basis_rank: int,
    seed: int,
) -> PlannerSearchConfig:
    config = PlannerSearchConfig(
        parameterization=str(parameterization),
        num_samples=int(num_samples),
        iterations=int(iterations),
        elite_fraction=float(elite_fraction),
        return_topk=int(return_topk),
        noise_scale=float(noise_scale),
        min_std_scale=float(min_std_scale),
        std_decay=float(std_decay),
        basis_rank=int(basis_rank),
        seed=int(seed),
    )
    config.validate()
    return config


def planner_window_seed(seed: int, window_id: str | None) -> int:
    key = f"{int(seed)}:{'' if window_id is None else str(window_id)}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) & 0x7FFFFFFF


def _smooth_temporal_noise(noise: np.ndarray) -> np.ndarray:
    arr = np.asarray(noise, dtype=np.float32)
    if arr.ndim == 2:
        if int(arr.shape[0]) <= 2:
            return arr.astype(np.float32, copy=False)
        padded = np.pad(arr, ((1, 1), (0, 0)), mode="edge")
        smoothed = 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]
        return smoothed.astype(np.float32, copy=False)
    if arr.ndim == 3:
        if int(arr.shape[1]) <= 2:
            return arr.astype(np.float32, copy=False)
        padded = np.pad(arr, ((0, 0), (1, 1), (0, 0)), mode="edge")
        smoothed = 0.25 * padded[:, :-2] + 0.5 * padded[:, 1:-1] + 0.25 * padded[:, 2:]
        return smoothed.astype(np.float32, copy=False)
    raise ValueError(f"Expected temporal noise with shape [T,D] or [N,T,D], got {arr.shape}")


def _finite_scores(scores: np.ndarray) -> np.ndarray:
    vec = np.asarray(scores, dtype=np.float32).reshape(-1)
    finite = np.isfinite(vec)
    return np.where(finite, vec, -np.inf).astype(np.float32, copy=False)


def _clip_chunk_values(
    chunks: np.ndarray,
    *,
    lower_bound: np.ndarray | None,
    upper_bound: np.ndarray | None,
) -> np.ndarray:
    arr = np.asarray(chunks, dtype=np.float32)
    lo = None if lower_bound is None else np.asarray(lower_bound, dtype=np.float32)
    hi = None if upper_bound is None else np.asarray(upper_bound, dtype=np.float32)
    if lo is not None and hi is not None:
        return np.clip(arr, lo, hi).astype(np.float32, copy=False)
    if lo is not None:
        return np.maximum(arr, lo).astype(np.float32, copy=False)
    if hi is not None:
        return np.minimum(arr, hi).astype(np.float32, copy=False)
    return arr.astype(np.float32, copy=False)


def _temporal_basis(length: int, rank: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, int(length), dtype=np.float32)
    basis: list[np.ndarray] = [np.ones_like(t, dtype=np.float32)]
    if int(rank) >= 2:
        basis.append((t - 0.5).astype(np.float32, copy=False))
    if int(rank) >= 3:
        quad = ((t - 0.5) ** 2).astype(np.float32, copy=False)
        basis.append((quad - float(np.mean(quad))).astype(np.float32, copy=False))
    if int(rank) >= 4:
        basis.append(np.sin(np.pi * t).astype(np.float32, copy=False))
    idx = 4
    while len(basis) < int(rank):
        freq = (idx - 2) // 2 + 2
        if idx % 2 == 0:
            basis.append(np.sin(np.pi * freq * t).astype(np.float32, copy=False))
        else:
            basis.append(np.cos(np.pi * freq * t).astype(np.float32, copy=False))
        idx += 1
    mat = np.stack(basis[: int(rank)], axis=0).astype(np.float32, copy=False)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return (mat / np.maximum(norms, 1e-6)).astype(np.float32, copy=False)


def _group_slices(action_dim: int) -> list[slice]:
    if int(action_dim) % 9 != 0:
        return [slice(0, int(action_dim))]
    groups: list[slice] = []
    for offset in range(0, int(action_dim), 9):
        groups.append(slice(offset, offset + 3))
        groups.append(slice(offset + 3, offset + 9))
    return groups


def _basis_group_chunk_from_params(
    base: np.ndarray,
    params: np.ndarray,
    *,
    basis: np.ndarray,
    groups: list[slice],
) -> np.ndarray:
    arr = np.asarray(params, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.reshape(1, arr.shape[0], arr.shape[1])
    n, rank, num_groups = arr.shape
    out = np.repeat(base.reshape(1, *base.shape), repeats=n, axis=0).astype(np.float32, copy=False)
    temporal = np.einsum("nkg,kt->ntg", arr, basis, optimize=True).astype(np.float32, copy=False)
    for group_idx, sl in enumerate(groups):
        out[:, :, sl] += temporal[:, :, group_idx : group_idx + 1]
    return out.astype(np.float32, copy=False)


def _support_mix_chunk_from_params(
    base: np.ndarray, params: np.ndarray, *, anchor_chunks: np.ndarray
) -> np.ndarray:
    arr = np.asarray(params, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, arr.shape[0])
    anchors = np.asarray(anchor_chunks, dtype=np.float32)
    if anchors.ndim != 3:
        raise ValueError(f"Expected anchor_chunks with shape [K,T,D], got {anchors.shape}")
    deltas = anchors - base.reshape(1, *base.shape)
    mixed = np.einsum("nk,ktd->ntd", arr, deltas, optimize=True).astype(np.float32, copy=False)
    return (base.reshape(1, *base.shape) + mixed).astype(np.float32, copy=False)


def _cem_optimize_raw_chunk(
    *,
    base: np.ndarray,
    config: PlannerSearchConfig,
    score_batch_fn: ScoreBatchFn,
    rng: np.random.Generator,
    base_scale: float,
    elite_count: int,
    lower_bound: np.ndarray | None,
    upper_bound: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    mean = base.copy()
    std = np.full_like(base, float(config.noise_scale) * base_scale, dtype=np.float32)
    min_std = np.full_like(base, float(config.min_std_scale) * base_scale, dtype=np.float32)
    archive_chunks: list[np.ndarray] = []
    archive_scores: list[np.ndarray] = []

    total_iterations = max(1, int(config.iterations))
    for _ in range(total_iterations):
        noise = rng.standard_normal(size=(int(config.num_samples),) + base.shape).astype(
            np.float32, copy=False
        )
        noise = _smooth_temporal_noise(noise)
        population = mean.reshape(1, *base.shape) + noise * std.reshape(1, *base.shape)
        population = _clip_chunk_values(
            population, lower_bound=lower_bound, upper_bound=upper_bound
        )
        scores = _finite_scores(score_batch_fn(population.astype(np.float32, copy=False)))
        archive_chunks.append(population.astype(np.float32, copy=False))
        archive_scores.append(scores)

        elite_idx = np.argpartition(-scores, kth=elite_count - 1)[:elite_count]
        elite = population[elite_idx].astype(np.float32, copy=False)
        mean = elite.mean(axis=0).astype(np.float32, copy=False)
        mean = _clip_chunk_values(mean, lower_bound=lower_bound, upper_bound=upper_bound)
        elite_std = elite.std(axis=0).astype(np.float32, copy=False)
        std = np.maximum(elite_std * float(config.std_decay), min_std).astype(
            np.float32, copy=False
        )

    chunks = np.concatenate(archive_chunks, axis=0).astype(np.float32, copy=False)
    scores = np.concatenate(archive_scores, axis=0).astype(np.float32, copy=False)
    stats = {
        "planner_iterations": float(total_iterations),
        "planner_elite_count": float(elite_count),
        "planner_archive_size": float(scores.shape[0]),
        "planner_mean_score": float(np.mean(scores)) if scores.size else 0.0,
    }
    return chunks, scores, stats


def _cem_optimize_basis_groups(
    *,
    base: np.ndarray,
    config: PlannerSearchConfig,
    score_batch_fn: ScoreBatchFn,
    rng: np.random.Generator,
    base_scale: float,
    elite_count: int,
    lower_bound: np.ndarray | None,
    upper_bound: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    basis = _temporal_basis(int(base.shape[0]), int(config.basis_rank))
    groups = _group_slices(int(base.shape[1]))
    mean = np.zeros((int(config.basis_rank), len(groups)), dtype=np.float32)
    std = np.full_like(mean, float(config.noise_scale) * base_scale, dtype=np.float32)
    min_std = np.full_like(mean, float(config.min_std_scale) * base_scale, dtype=np.float32)
    archive_chunks: list[np.ndarray] = []
    archive_scores: list[np.ndarray] = []

    total_iterations = max(1, int(config.iterations))
    for _ in range(total_iterations):
        noise = rng.standard_normal(size=(int(config.num_samples),) + mean.shape).astype(
            np.float32, copy=False
        )
        params = mean.reshape(1, *mean.shape) + noise * std.reshape(1, *std.shape)
        population = _basis_group_chunk_from_params(base, params, basis=basis, groups=groups)
        population = _clip_chunk_values(
            population, lower_bound=lower_bound, upper_bound=upper_bound
        )
        scores = _finite_scores(score_batch_fn(population.astype(np.float32, copy=False)))
        archive_chunks.append(population.astype(np.float32, copy=False))
        archive_scores.append(scores)

        elite_idx = np.argpartition(-scores, kth=elite_count - 1)[:elite_count]
        elite_params = params[elite_idx].astype(np.float32, copy=False)
        mean = elite_params.mean(axis=0).astype(np.float32, copy=False)
        elite_std = elite_params.std(axis=0).astype(np.float32, copy=False)
        std = np.maximum(elite_std * float(config.std_decay), min_std).astype(
            np.float32, copy=False
        )

    chunks = np.concatenate(archive_chunks, axis=0).astype(np.float32, copy=False)
    scores = np.concatenate(archive_scores, axis=0).astype(np.float32, copy=False)
    stats = {
        "planner_iterations": float(total_iterations),
        "planner_elite_count": float(elite_count),
        "planner_archive_size": float(scores.shape[0]),
        "planner_mean_score": float(np.mean(scores)) if scores.size else 0.0,
        "planner_parameter_dim": float(mean.size),
        "planner_group_count": float(len(groups)),
        "planner_basis_rank": float(config.basis_rank),
    }
    return chunks, scores, stats


def _cem_optimize_support_mix(
    *,
    base: np.ndarray,
    config: PlannerSearchConfig,
    score_batch_fn: ScoreBatchFn,
    rng: np.random.Generator,
    elite_count: int,
    anchor_chunks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    anchors = np.asarray(anchor_chunks, dtype=np.float32)
    if anchors.ndim != 3 or int(anchors.shape[0]) == 0:
        raise ValueError(
            f"support_mix requires non-empty anchor_chunks with shape [K,T,D], got {anchors.shape}"
        )
    num_anchors = int(anchors.shape[0])
    mean = np.zeros((num_anchors,), dtype=np.float32)
    std = np.full_like(mean, float(max(config.noise_scale, 0.05)), dtype=np.float32)
    min_std = np.full_like(mean, float(max(config.min_std_scale, 0.01)), dtype=np.float32)
    archive_chunks: list[np.ndarray] = []
    archive_scores: list[np.ndarray] = []

    total_iterations = max(1, int(config.iterations))
    for _ in range(total_iterations):
        params = (
            mean.reshape(1, -1)
            + rng.standard_normal(size=(int(config.num_samples), num_anchors)).astype(
                np.float32, copy=False
            )
            * std.reshape(1, -1)
        ).astype(np.float32, copy=False)
        population = _support_mix_chunk_from_params(base, params, anchor_chunks=anchors)
        scores = _finite_scores(score_batch_fn(population.astype(np.float32, copy=False)))
        archive_chunks.append(population.astype(np.float32, copy=False))
        archive_scores.append(scores)

        elite_idx = np.argpartition(-scores, kth=elite_count - 1)[:elite_count]
        elite_params = params[elite_idx].astype(np.float32, copy=False)
        mean = elite_params.mean(axis=0).astype(np.float32, copy=False)
        elite_std = elite_params.std(axis=0).astype(np.float32, copy=False)
        std = np.maximum(elite_std * float(config.std_decay), min_std).astype(
            np.float32, copy=False
        )

    chunks = np.concatenate(archive_chunks, axis=0).astype(np.float32, copy=False)
    scores = np.concatenate(archive_scores, axis=0).astype(np.float32, copy=False)
    stats = {
        "planner_iterations": float(total_iterations),
        "planner_elite_count": float(elite_count),
        "planner_archive_size": float(scores.shape[0]),
        "planner_mean_score": float(np.mean(scores)) if scores.size else 0.0,
        "planner_parameter_dim": float(num_anchors),
        "planner_anchor_count": float(num_anchors),
    }
    return chunks, scores, stats


def cem_planner_action_chunks(
    base_action_chunk: np.ndarray,
    *,
    config: PlannerSearchConfig,
    score_batch_fn: ScoreBatchFn,
    anchor_chunks: np.ndarray | None = None,
    window_id: str | None = None,
    lower_bound: np.ndarray | None = None,
    upper_bound: np.ndarray | None = None,
    scale_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    config.validate()
    base = np.asarray(base_action_chunk, dtype=np.float32)
    if base.ndim != 2:
        raise ValueError(f"Expected base_action_chunk with shape [T,D], got {base.shape}")
    if int(config.num_samples) == 0 or int(config.return_topk) == 0:
        stats = {
            "planner_iterations": float(config.iterations),
            "planner_elite_count": float(
                max(1, int(round(float(config.elite_fraction) * max(1, int(config.num_samples)))))
            ),
            "planner_archive_size": 0.0,
            "planner_best_score": 0.0,
            "planner_mean_score": 0.0,
        }
        return (
            np.zeros((0, base.shape[0], base.shape[1]), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            stats,
        )

    rng = np.random.default_rng(planner_window_seed(int(config.seed), window_id))
    if scale_override is None:
        base_scale = max(1e-3, float(np.std(base)))
        if lower_bound is not None and upper_bound is not None:
            span = np.asarray(upper_bound, dtype=np.float32) - np.asarray(
                lower_bound, dtype=np.float32
            )
            base_scale = max(base_scale, float(np.mean(np.abs(span))) / 6.0)
    else:
        base_scale = max(1e-3, float(scale_override))
    elite_count = max(
        1,
        min(
            int(config.num_samples),
            int(round(float(config.elite_fraction) * int(config.num_samples))),
        ),
    )
    if str(config.parameterization) == "basis_groups":
        archive_chunks_arr, archive_scores_arr, stats = _cem_optimize_basis_groups(
            base=base,
            config=config,
            score_batch_fn=score_batch_fn,
            rng=rng,
            base_scale=base_scale,
            elite_count=elite_count,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
        )
    elif str(config.parameterization) == "support_mix":
        if anchor_chunks is None:
            raise ValueError("support_mix parameterization requires anchor_chunks")
        archive_chunks_arr, archive_scores_arr, stats = _cem_optimize_support_mix(
            base=base,
            config=config,
            score_batch_fn=score_batch_fn,
            rng=rng,
            elite_count=elite_count,
            anchor_chunks=np.asarray(anchor_chunks, dtype=np.float32, copy=False),
        )
    else:
        archive_chunks_arr, archive_scores_arr, stats = _cem_optimize_raw_chunk(
            base=base,
            config=config,
            score_batch_fn=score_batch_fn,
            rng=rng,
            base_scale=base_scale,
            elite_count=elite_count,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
        )
    order = np.argsort(-archive_scores_arr)
    topk = max(0, min(int(config.return_topk), int(order.shape[0])))
    chosen = order[:topk]

    stats["planner_parameterization"] = str(config.parameterization)
    stats["planner_best_score"] = float(archive_scores_arr[chosen[0]]) if topk > 0 else 0.0
    return (
        archive_chunks_arr[chosen].astype(np.float32, copy=False),
        archive_scores_arr[chosen].astype(np.float32, copy=False),
        stats,
    )


def sample_planner_action_chunks(
    base_action_chunk: np.ndarray,
    *,
    config: PlannerSearchConfig,
    score_batch_fn: ScoreBatchFn,
    anchor_chunks: np.ndarray | None = None,
    window_id: str | None = None,
    lower_bound: np.ndarray | None = None,
    upper_bound: np.ndarray | None = None,
    scale_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    return cem_planner_action_chunks(
        base_action_chunk,
        config=config,
        score_batch_fn=score_batch_fn,
        anchor_chunks=anchor_chunks,
        window_id=window_id,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        scale_override=scale_override,
    )
