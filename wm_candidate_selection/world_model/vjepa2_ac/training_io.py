from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from wm_candidate_selection.data.indexer import WindowRef
from wm_candidate_selection.evaluation.run_io import load_episode_split_manifest
from wm_candidate_selection.utils.paths import BenchmarkPaths
from wm_candidate_selection.world_model.vjepa2_ac.action_repr import (
    ActionConditioningSpec,
    PolicyStateReader,
    RawActionDeltaReader,
    transition_action_from_windows,
)
from wm_candidate_selection.world_model.vjepa2_ac.io import load_manifest, load_windows_map


@dataclass(frozen=True)
class TransitionPair:
    idx_curr: int
    idx_next: int
    action_vec: np.ndarray
    mask_vec: np.ndarray
    task: str
    episode_id: str


@dataclass(frozen=True)
class TransitionBundle:
    world_model_dir: Path
    manifest: dict[str, Any]
    embeddings: np.memmap
    window_ids: list[str]
    train_pairs: list[TransitionPair]
    val_pairs: list[TransitionPair]
    latent_dim: int
    action_dim: int
    mask_dim: int
    windows_pkl: Path
    split_info: dict[str, Any]


def _count_non_empty_lines(path: Path) -> int:
    with Path(path).open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _check_row_alignment(expected_rows: int, *paths: Path) -> bool:
    return all(_count_non_empty_lines(path) == int(expected_rows) for path in paths)


def _world_model_dir_is_complete(path: Path) -> bool:
    base = Path(path)
    manifest_path = base / "manifest.json"
    emb_path = base / "embeddings.npy"
    ids_path = base / "window_ids.txt"
    cond_path = base / "conditioning.jsonl"
    if not all(p.exists() for p in (manifest_path, emb_path, ids_path, cond_path)):
        return False
    try:
        emb_rows = int(np.load(emb_path, mmap_mode="r").shape[0])
    except Exception:
        return False
    return _check_row_alignment(emb_rows, ids_path, cond_path)


def resolve_world_model_dir(split_name: str, world_model_dir: Path | None) -> Path:
    if world_model_dir is not None:
        selected = Path(world_model_dir)
        if not _world_model_dir_is_complete(selected):
            raise FileNotFoundError(
                f"World-model directory is incomplete or inconsistent: {selected}"
            )
        return selected
    runs_root = BenchmarkPaths.from_env().runs_root
    dataset_name = split_name.replace("train_part", "egodex_")
    split_root = runs_root / "world_model" / "vjepa2_ac" / "extraction" / dataset_name
    manifests = list(split_root.glob("*/*/manifest.json"))
    candidates = [
        manifest.parent for manifest in manifests if _world_model_dir_is_complete(manifest.parent)
    ]
    if not candidates:
        raise FileNotFoundError(f"No complete world-model extraction found under: {split_root}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _mask_vec(payload: dict[str, Any]) -> np.ndarray:
    summary = payload.get("mask_summary")
    if not isinstance(summary, dict):
        return np.zeros(3, dtype=np.float32)
    return np.asarray(
        [
            float(summary.get("num_frames", 0.0)),
            float(summary.get("num_boxes", 0.0)),
            float(summary.get("num_masks", 0.0)),
        ],
        dtype=np.float32,
    )


def _parse_mask_features(conditioning_path: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with Path(conditioning_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            window_id = str(payload.get("window_id", ""))
            if window_id:
                out[window_id] = _mask_vec(payload)
    return out


def _episode_bucket(task: str, episode_id: str, seed: int) -> float:
    digest = hashlib.sha1(f"{int(seed)}:{task}/{episode_id}".encode("utf-8")).hexdigest()
    return float(int(digest[:8], 16)) / float(0xFFFFFFFF)


def _resolve_windows_pkl(manifest: dict[str, Any], windows_pkl: Path | None) -> Path:
    raw = (
        str(windows_pkl).strip()
        if windows_pkl is not None
        else str(manifest.get("windows_pkl", {}).get("path", "")).strip()
    )
    if not raw:
        raise ValueError(
            "World-model manifest missing windows_pkl.path and --windows_pkl was not provided"
        )
    selected = Path(raw)
    if selected.exists():
        return selected
    runs_root = BenchmarkPaths.from_env().runs_root
    marker = "egodex/"
    selected_txt = selected.as_posix()
    if marker in selected_txt:
        remapped = runs_root / selected_txt[selected_txt.index(marker) :]
        if remapped.exists():
            return remapped
    raise FileNotFoundError(f"Windows index not found: {selected}")


def _cache_contract_matches(
    cached: dict[str, Any],
    expected: dict[str, Any],
) -> bool:
    """Ignore only absolute mount aliases; retain all content/spec identity fields."""
    ignored = {"windows_pkl"}
    cached_semantic = {key: value for key, value in cached.items() if key not in ignored}
    expected_semantic = {key: value for key, value in expected.items() if key not in ignored}
    return cached_semantic == expected_semantic


def _split_pairs(
    all_pairs: list[TransitionPair],
    val_ratio: float,
    seed: int,
    *,
    eval_episode_ids: set[str] | None = None,
) -> tuple[list[TransitionPair], list[TransitionPair], dict[str, Any]]:
    if len(all_pairs) < 2:
        raise ValueError(
            "Need at least 2 transition pairs to build non-overlapping train/val splits"
        )
    if eval_episode_ids is not None:
        train_pairs = [
            pair for pair in all_pairs if f"{pair.task}/{pair.episode_id}" not in eval_episode_ids
        ]
        val_pairs = [
            pair for pair in all_pairs if f"{pair.task}/{pair.episode_id}" in eval_episode_ids
        ]
        if train_pairs and val_pairs:
            all_episode_ids = {f"{pair.task}/{pair.episode_id}" for pair in all_pairs}
            return (
                train_pairs,
                val_pairs,
                {
                    "split_source": "episode_split_manifest",
                    "num_total_episodes": int(len(all_episode_ids)),
                    "num_train_episodes": int(len(all_episode_ids - eval_episode_ids)),
                    "num_eval_episodes": int(len(all_episode_ids & eval_episode_ids)),
                },
            )
    val = float(val_ratio)
    if not (0.0 < val < 1.0):
        raise ValueError(f"val_ratio must be in (0,1), got {val_ratio}")
    train_pairs: list[TransitionPair] = []
    val_pairs: list[TransitionPair] = []
    for pair in all_pairs:
        if _episode_bucket(pair.task, pair.episode_id, int(seed)) < val:
            val_pairs.append(pair)
        else:
            train_pairs.append(pair)
    if train_pairs and val_pairs:
        all_episode_ids = {f"{pair.task}/{pair.episode_id}" for pair in all_pairs}
        eval_episode_ids = {f"{pair.task}/{pair.episode_id}" for pair in val_pairs}
        return (
            train_pairs,
            val_pairs,
            {
                "split_source": "val_ratio_hash",
                "num_total_episodes": int(len(all_episode_ids)),
                "num_train_episodes": int(len(all_episode_ids - eval_episode_ids)),
                "num_eval_episodes": int(len(eval_episode_ids)),
            },
        )
    cutoff = max(1, int(0.9 * len(all_pairs)))
    train_pairs = list(all_pairs[:cutoff])
    val_pairs = list(all_pairs[cutoff:]) or list(all_pairs[-1:])
    if len(all_pairs) > 1 and len(train_pairs) == len(all_pairs):
        train_pairs = list(all_pairs[:-1])
    all_episode_ids = {f"{pair.task}/{pair.episode_id}" for pair in all_pairs}
    eval_episode_ids = {f"{pair.task}/{pair.episode_id}" for pair in val_pairs}
    return (
        train_pairs,
        val_pairs,
        {
            "split_source": "fallback_tail",
            "num_total_episodes": int(len(all_episode_ids)),
            "num_train_episodes": int(len(all_episode_ids - eval_episode_ids)),
            "num_eval_episodes": int(len(eval_episode_ids)),
        },
    )


def load_transition_bundle(
    *,
    split_name: str,
    world_model_dir: Path | None,
    windows_pkl: Path | None,
    action_repr: str,
    action_keys: tuple[str, ...],
    obs_len: int,
    pred_len: int,
    val_ratio: float,
    max_pairs: int | None,
    seed: int,
    episode_split_manifest: Path | None,
    train_episode_allowlist: Path | None = None,
    transition_pairs_cache: Path | None = None,
) -> TransitionBundle:
    source_dir = resolve_world_model_dir(split_name=split_name, world_model_dir=world_model_dir)
    manifest = load_manifest(source_dir / "manifest.json")
    source_split = str(manifest.get("split_name", split_name))
    if not source_split.startswith("train"):
        raise ValueError(
            f"Refusing non-training V-JEPA extraction for curriculum training: {source_split}"
        )
    windows_pkl_path = _resolve_windows_pkl(manifest, windows_pkl)

    embeddings = np.load(source_dir / "embeddings.npy", mmap_mode="r")
    window_ids = [
        line.strip()
        for line in (source_dir / "window_ids.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if int(embeddings.shape[0]) != len(window_ids):
        raise ValueError(
            f"World-model row mismatch: embeddings={embeddings.shape[0]} ids={len(window_ids)}"
        )

    mask_features = _parse_mask_features(source_dir / "conditioning.jsonl")
    windows_map = load_windows_map(windows_pkl_path)

    by_episode: dict[tuple[str, str], list[tuple[int, int, WindowRef, np.ndarray]]] = {}
    for idx, window_id in enumerate(window_ids):
        window = windows_map.get(window_id)
        if window is None:
            raise KeyError(f"Window '{window_id}' missing from windows index: {windows_pkl_path}")
        key = (str(window.task), str(window.episode_id))
        by_episode.setdefault(key, []).append(
            (
                int(idx),
                int(window.t0),
                window,
                mask_features.get(window_id, np.zeros(3, dtype=np.float32)),
            )
        )

    spec = ActionConditioningSpec(
        action_repr=str(action_repr),
        action_keys=tuple(str(key) for key in action_keys),
        obs_len=int(obs_len),
        pred_len=int(pred_len),
    )
    spec.validate()
    cache_contract = {
        "schema_version": "wm_candidate_selection.vjepa2_ac_transition_pairs_cache.v1",
        "source_build_id": str(manifest.get("build_id")),
        "windows_pkl": str(windows_pkl_path),
        "windows_pkl_size": int(windows_pkl_path.stat().st_size),
        "windows_pkl_mtime_ns": int(windows_pkl_path.stat().st_mtime_ns),
        "action_repr": str(spec.action_repr),
        "action_keys": list(spec.action_keys),
        "obs_len": int(spec.obs_len),
        "pred_len": int(spec.pred_len),
    }
    all_pairs: list[TransitionPair]
    action_dim: int | None
    cache_path = None if transition_pairs_cache is None else Path(transition_pairs_cache)
    if cache_path is not None and cache_path.is_file():
        with cache_path.open("rb") as handle:
            cached = pickle.load(handle)
        if not _cache_contract_matches(cached.get("contract", {}), cache_contract):
            raise ValueError(f"Transition-pair cache contract mismatch: {cache_path}")
        all_pairs = cached["pairs"]
        action_dim = int(cached["action_dim"])
    else:
        raw_reader = (
            RawActionDeltaReader(spec.action_keys[0])
            if str(spec.action_repr) == "hdf5_delta"
            else None
        )
        policy_reader = (
            PolicyStateReader(spec.action_keys) if str(spec.action_repr) != "hdf5_delta" else None
        )
        all_pairs = []
        action_dim = None
        try:
            for (task, episode_id), rows in sorted(by_episode.items()):
                rows.sort(key=lambda row: row[1])
                for current, nxt in zip(rows[:-1], rows[1:]):
                    idx_curr, t0_curr, w_curr, mask_vec = current
                    idx_next, t0_next, w_next, _ = nxt
                    if int(t0_next) <= int(t0_curr):
                        continue
                    if str(w_curr.hdf5_path) != str(w_next.hdf5_path):
                        continue
                    action_vec = transition_action_from_windows(
                        current_window=w_curr,
                        next_window=w_next,
                        spec=spec,
                        raw_reader=raw_reader,
                        policy_reader=policy_reader,
                    )
                    if action_dim is None:
                        action_dim = int(action_vec.shape[0])
                    elif int(action_vec.shape[0]) != int(action_dim):
                        raise ValueError(
                            f"Inconsistent action dim at {w_curr.hdf5_path}: "
                            f"expected {action_dim}, got {action_vec.shape[0]}"
                        )
                    all_pairs.append(
                        TransitionPair(
                            idx_curr=int(idx_curr),
                            idx_next=int(idx_next),
                            action_vec=action_vec,
                            mask_vec=np.asarray(mask_vec, dtype=np.float32),
                            task=str(task),
                            episode_id=str(episode_id),
                        )
                    )
        finally:
            if raw_reader is not None:
                raw_reader.close()
            if policy_reader is not None:
                policy_reader.close()
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
            with temporary.open("wb") as handle:
                pickle.dump(
                    {
                        "contract": cache_contract,
                        "pairs": all_pairs,
                        "action_dim": int(action_dim or 0),
                    },
                    handle,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            temporary.replace(cache_path)

    if not all_pairs:
        raise RuntimeError(
            "No valid transition pairs were built from world-model embeddings/windows"
        )

    eval_episode_ids: set[str] | None = None
    split_info: dict[str, Any]
    if episode_split_manifest is not None:
        split_manifest = load_episode_split_manifest(episode_split_manifest)
        eval_episode_ids = {str(item) for item in split_manifest.get("eval_episode_ids", [])}
        manifest_train_episode_ids = {
            str(item) for item in split_manifest.get("train_episode_ids", [])
        }
        overlap = manifest_train_episode_ids & eval_episode_ids
        if overlap:
            raise ValueError(
                f"Episode split manifest has {len(overlap)} train/eval episode overlaps"
            )
    train_pairs, val_pairs, split_info = _split_pairs(
        all_pairs,
        val_ratio=float(val_ratio),
        seed=int(seed),
        eval_episode_ids=eval_episode_ids,
    )
    allowed_train_episode_ids: set[str] | None = None
    if train_episode_allowlist is not None:
        allowlist_path = Path(train_episode_allowlist)
        allowed_train_episode_ids = {
            line.strip()
            for line in allowlist_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        if not allowed_train_episode_ids:
            raise ValueError(f"Train episode allowlist is empty: {allowlist_path}")
        if eval_episode_ids is not None:
            overlap = allowed_train_episode_ids & eval_episode_ids
            if overlap:
                raise ValueError(
                    f"Train episode allowlist overlaps {len(overlap)} frozen validation episodes"
                )
        train_pairs = [
            pair
            for pair in train_pairs
            if f"{pair.task}/{pair.episode_id}" in allowed_train_episode_ids
        ]
        if not train_pairs:
            raise ValueError(
                f"Train episode allowlist selected no transition pairs: {allowlist_path}"
            )
        split_info["train_episode_allowlist"] = str(allowlist_path)
        split_info["num_allowed_train_episodes"] = int(len(allowed_train_episode_ids))
    if max_pairs is not None and int(max_pairs) > 0 and len(train_pairs) > int(max_pairs):
        keep = np.sort(
            np.random.default_rng(int(seed)).choice(
                len(train_pairs), size=int(max_pairs), replace=False
            )
        )
        train_pairs = [train_pairs[int(i)] for i in keep]
    split_info["episode_split_manifest"] = (
        None if episode_split_manifest is None else str(episode_split_manifest)
    )
    latent_dim = int(embeddings.shape[1]) if int(embeddings.ndim) > 1 else int(embeddings.shape[0])
    if int(latent_dim) <= 0:
        raise ValueError(f"Invalid latent dimension from embeddings shape: {embeddings.shape}")
    resolved_action_dim = (
        int(action_dim) if action_dim is not None else int(train_pairs[0].action_vec.shape[0])
    )
    mask_dim = int(train_pairs[0].mask_vec.shape[0])

    return TransitionBundle(
        world_model_dir=source_dir,
        manifest=manifest,
        embeddings=embeddings,
        window_ids=window_ids,
        train_pairs=train_pairs,
        val_pairs=val_pairs,
        latent_dim=int(latent_dim),
        action_dim=int(resolved_action_dim),
        mask_dim=int(mask_dim),
        windows_pkl=windows_pkl_path,
        split_info=split_info,
    )
