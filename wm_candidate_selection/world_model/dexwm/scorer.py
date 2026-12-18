"""Training-only support and native DexWM candidate scoring.

The generic guard's pooled latent is insufficient for DexWM. This adapter
requires patch tokens from the last observed frame and never accepts a goal.
Full evaluation output and sharding are handled by the evaluation layer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from wm_candidate_selection.world_model.evaluation_contract import assert_disjoint_episode_sources
from wm_candidate_selection.world_model.scorer_base import CAUSAL_ACCESS, InformationAccess

from .upstream_runtime import UpstreamDexWMRuntime


def load_support_bank(
    bank_emb_dir: Path,
    windows_by_id: Mapping[str, Any],
    *,
    per_task_limit: int,
    seed: int,
) -> dict[str, Any]:
    emb_mm = np.load(Path(bank_emb_dir) / "emb.npy", mmap_mode="r")
    rows_by_id: dict[str, int] = {}
    with (Path(bank_emb_dir) / "ids.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                wid = str(row["window_id"])
                if wid in windows_by_id:
                    rows_by_id[wid] = int(row.get("row", len(rows_by_id)))
    if not rows_by_id:
        raise RuntimeError(f"No usable bank ids found in {bank_emb_dir}")
    rng = np.random.default_rng(int(seed))
    shuffled_ids = list(windows_by_id.keys())
    rng.shuffle(shuffled_ids)
    per_task: dict[str, int] = {}
    ids: list[str] = []
    for wid in shuffled_ids:
        if wid not in rows_by_id:
            continue
        task = wid.split("/", 1)[0]
        if per_task.get(task, 0) >= int(per_task_limit):
            continue
        ids.append(wid)
        per_task[task] = per_task.get(task, 0) + 1
    if not ids:
        raise RuntimeError(f"No support ids remain after task cap for {bank_emb_dir}")
    rows = np.asarray([rows_by_id[wid] for wid in ids], dtype=np.int64)
    emb = np.asarray(emb_mm[rows], dtype=np.float32)
    tasks = np.asarray([wid.split("/", 1)[0] for wid in ids], dtype=object)
    task_rows = {str(task): np.flatnonzero(tasks == task) for task in np.unique(tasks)}
    return {
        "emb": emb,
        "ids": ids,
        "task_rows": task_rows,
        "per_task_counts": {str(task): int(len(indices)) for task, indices in task_rows.items()},
    }


def nearest_support_latents(
    query: np.ndarray,
    bank: Mapping[str, Any],
    *,
    task: str,
    topk: int,
    task_scoped: bool = False,
) -> np.ndarray:
    emb = np.asarray(bank["emb"], dtype=np.float32)
    task_rows = np.asarray(bank.get("task_rows", {}).get(str(task), ()), dtype=np.int64)
    rows = (
        task_rows if bool(task_scoped) and task_rows.size else np.arange(len(emb), dtype=np.int64)
    )
    subset = emb[rows]
    query_vec = np.asarray(query, dtype=np.float32).reshape(1, -1)
    if subset.ndim != 2 or subset.shape[1] != query_vec.shape[1]:
        raise ValueError(
            f"DexWM support/query shape mismatch: support={subset.shape} query={query_vec.shape}"
        )
    dists = np.sum(np.square(subset - query_vec), axis=1)
    k = min(max(1, int(topk)), len(subset))
    nearest = np.argpartition(dists, kth=k - 1)[:k]
    return np.asarray(subset[nearest], dtype=np.float32)


def dexwm_flat_actions_from_policy_chunk(action_chunk: np.ndarray) -> np.ndarray:
    chunk = np.asarray(action_chunk, dtype=np.float32)
    if chunk.ndim != 2 or chunk.shape[-1] != 18:
        raise ValueError(f"Expected policy action chunk shape (T,18), got {tuple(chunk.shape)}")
    sampled = np.rint(np.linspace(0, chunk.shape[0] - 1, 8)).astype(np.int32)
    return chunk[sampled].astype(np.float32, copy=False)


class DexWMNativeScorer:
    """Rank frozen actions against a bank from disjoint training episodes.

    Source native evaluation converts each 16-step wrist chunk to eight steps,
    retrieves nearby training states, then selects the largest runtime score.
    B2 includes candidate zero. B3 excludes it while preserving source indices.
    """

    def __init__(
        self,
        runtime: UpstreamDexWMRuntime,
        *,
        bank_emb_dir: Path,
        support_windows: Mapping[str, Any],
        evaluation_windows: Sequence[Any],
        support_split_role: str,
        retrieval_topk: int = 4,
        support_windows_per_task: int = 256,
        support_seed: int = 42,
        support_task_scoped: bool = False,
        candidate_batch_size: int = 1,
    ) -> None:
        if support_split_role not in {"training_only", "training_split"}:
            raise ValueError("DexWM primary scoring requires training-only support")
        self.support_episode_overlap_count = assert_disjoint_episode_sources(
            evaluation_windows, support_windows.values()
        )
        if candidate_batch_size < 1:
            raise ValueError("candidate_batch_size must be >= 1")
        self.candidate_batch_size = candidate_batch_size
        self.runtime = runtime
        self.bank = load_support_bank(
            bank_emb_dir,
            support_windows,
            per_task_limit=support_windows_per_task,
            seed=support_seed,
        )
        self.retrieval_topk = retrieval_topk
        self.support_task_scoped = support_task_scoped

    def wm_family(self) -> str:
        return "dexwm"

    def information_access(self) -> InformationAccess:
        return CAUSAL_ACCESS

    def score_candidates(
        self,
        *,
        observation_patch_tokens: np.ndarray,
        candidates: Sequence[np.ndarray],
        rel_t: np.ndarray,
        task: str,
        branch: str = "b2",
    ) -> dict[str, Any]:
        if branch not in {"b2", "b3"}:
            raise ValueError("branch must be b2 or b3")
        eligible = np.arange(0 if branch == "b2" else 1, len(candidates), dtype=np.int64)
        if not len(eligible):
            raise ValueError("DexWM requires at least one eligible candidate")
        tokens = np.asarray(observation_patch_tokens, dtype=np.float32)
        if tokens.ndim != 4 or tokens.shape[:2] != (1, 1):
            raise ValueError("DexWM needs observation-only patch tokens (1,1,P,D)")
        support = nearest_support_latents(
            tokens[0, 0].mean(axis=0),
            self.bank,
            task=task,
            topk=self.retrieval_topk,
            task_scoped=self.support_task_scoped,
        )
        actions = np.stack([dexwm_flat_actions_from_policy_chunk(candidates[i]) for i in eligible])
        scores = np.concatenate(
            [
                self.runtime.score_action_candidates(
                    tokens,
                    actions[start : start + self.candidate_batch_size],
                    np.asarray(rel_t).reshape(1, -1),
                    support,
                )
                for start in range(0, len(actions), self.candidate_batch_size)
            ]
        ).astype(np.float32, copy=False)
        return {
            "scores": scores,
            "eligible_indices": eligible,
            "selected_index": int(eligible[int(np.argmax(scores))]),
        }
