from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np

from wm_candidate_selection.data.hdf5_io import read_window
from wm_candidate_selection.data.indexer import WindowRef
from wm_candidate_selection.policy.shared.constants import DEFAULT_ACTION_KEYS
from wm_candidate_selection.policy.shared.transforms import (
    stack_policy_state_targets,
    tf_to_policy_state_np,
)

POLICY_STATE_DIM_PER_KEY = 9
RAW_MATRIX_DIM = 16
DEFAULT_VJEPA2_AC_ACTION_REPR = "policy_state_delta"
POLICY_CHUNK_DELTA_REPR = "policy_chunk_delta"


@dataclass(frozen=True)
class ActionConditioningSpec:
    action_repr: str = DEFAULT_VJEPA2_AC_ACTION_REPR
    action_keys: tuple[str, ...] = DEFAULT_ACTION_KEYS
    obs_len: int = 16
    pred_len: int = 16

    def validate(self) -> None:
        if str(self.action_repr) not in {
            "policy_state_delta",
            POLICY_CHUNK_DELTA_REPR,
            "hdf5_delta",
        }:
            raise ValueError(f"Unsupported action_repr: {self.action_repr}")
        if not self.action_keys:
            raise ValueError("Expected at least one action key")
        if str(self.action_repr) == "hdf5_delta" and len(self.action_keys) != 1:
            raise ValueError("hdf5_delta action_repr requires exactly one action key")
        if int(self.pred_len) <= 0:
            raise ValueError(f"pred_len must be positive, got {self.pred_len}")


def policy_state_dim(num_keys: int) -> int:
    return int(num_keys) * POLICY_STATE_DIM_PER_KEY


def policy_chunk_dim(num_keys: int, pred_len: int) -> int:
    return int(num_keys) * POLICY_STATE_DIM_PER_KEY * int(pred_len)


def raw_matrix_dim(num_keys: int) -> int:
    return int(num_keys) * RAW_MATRIX_DIM


def expected_action_dim(spec: ActionConditioningSpec) -> int:
    spec.validate()
    if str(spec.action_repr) == "policy_state_delta":
        return policy_state_dim(len(spec.action_keys))
    if str(spec.action_repr) == POLICY_CHUNK_DELTA_REPR:
        return policy_chunk_dim(len(spec.action_keys), int(spec.pred_len))
    return raw_matrix_dim(len(spec.action_keys))


def _read_transform_state(hdf5_path: Path, key: str, frame_index: int) -> np.ndarray:
    tf = read_window(Path(hdf5_path), str(key), int(frame_index), 1, dtype=np.float32)[0]
    return tf_to_policy_state_np(tf).reshape(-1).astype(np.float32, copy=False)


def policy_state_from_hdf5(
    hdf5_path: Path, *, frame_index: int, action_keys: Sequence[str]
) -> np.ndarray:
    parts = [
        _read_transform_state(Path(hdf5_path), str(key), int(frame_index)) for key in action_keys
    ]
    return np.concatenate(parts, axis=0).astype(np.float32, copy=False)


def policy_state_from_window(
    window: WindowRef, *, obs_len: int, action_keys: Sequence[str]
) -> np.ndarray:
    current_index = int(window.t0 + int(obs_len) - 1)
    return policy_state_from_hdf5(
        window.hdf5_path, frame_index=current_index, action_keys=action_keys
    )


def _future_policy_chunk_from_window(
    window: WindowRef, *, spec: ActionConditioningSpec
) -> np.ndarray:
    tf_by_key = [
        read_window(
            Path(window.hdf5_path),
            str(key),
            int(window.t0 + int(spec.obs_len)),
            int(spec.pred_len),
            dtype=np.float32,
        )
        for key in spec.action_keys
    ]
    return stack_policy_state_targets(tf_by_key).astype(np.float32, copy=False)


class RawActionDeltaReader:
    def __init__(self, action_key: str) -> None:
        self._action_key = str(action_key)
        self._handles: dict[str, h5py.File] = {}
        self._cache: dict[tuple[str, int], np.ndarray] = {}

    def _get_handle(self, hdf5_path: Path) -> h5py.File:
        key = str(Path(hdf5_path))
        handle = self._handles.get(key)
        if handle is not None:
            return handle
        handle = h5py.File(key, "r")
        if self._action_key not in handle:
            handle.close()
            raise KeyError(f"Missing action key '{self._action_key}' in {key}")
        self._handles[key] = handle
        return handle

    def vector(self, hdf5_path: Path, t0: int) -> np.ndarray:
        file_key = str(Path(hdf5_path))
        cache_key = (file_key, int(t0))
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        handle = self._get_handle(Path(hdf5_path))
        vec = np.asarray(handle[self._action_key][int(t0)], dtype=np.float32).reshape(-1)
        self._cache[cache_key] = vec
        return vec

    def delta(self, hdf5_path: Path, t0_curr: int, t0_next: int) -> np.ndarray:
        a = self.vector(Path(hdf5_path), int(t0_curr))
        b = self.vector(Path(hdf5_path), int(t0_next))
        if a.shape != b.shape:
            raise ValueError(f"Action shape mismatch at {hdf5_path}: {a.shape} vs {b.shape}")
        return (b - a).astype(np.float32, copy=False)

    def close(self) -> None:
        for handle in self._handles.values():
            try:
                handle.close()
            except Exception:
                pass
        self._handles.clear()
        self._cache.clear()


class PolicyStateReader:
    """Reuse one HDF5 handle while consecutive windows come from one episode."""

    def __init__(self, action_keys: Sequence[str]) -> None:
        self._action_keys = tuple(str(key) for key in action_keys)
        self._path: str | None = None
        self._handle: h5py.File | None = None

    def _get_handle(self, hdf5_path: Path) -> h5py.File:
        path = str(Path(hdf5_path))
        if self._handle is not None and self._path == path:
            return self._handle
        self.close()
        handle = h5py.File(path, "r")
        for key in self._action_keys:
            if key not in handle:
                handle.close()
                raise KeyError(f"Missing action key '{key}' in {path}")
        self._path = path
        self._handle = handle
        return handle

    def state(self, hdf5_path: Path, frame_index: int) -> np.ndarray:
        handle = self._get_handle(hdf5_path)
        parts = [
            tf_to_policy_state_np(
                np.asarray(handle[key][int(frame_index)], dtype=np.float32)
            ).reshape(-1)
            for key in self._action_keys
        ]
        return np.concatenate(parts, axis=0).astype(np.float32, copy=False)

    def future_chunk(self, hdf5_path: Path, *, start: int, length: int) -> np.ndarray:
        handle = self._get_handle(hdf5_path)
        tf_by_key = [
            np.asarray(handle[key][int(start) : int(start) + int(length)], dtype=np.float32)
            for key in self._action_keys
        ]
        return stack_policy_state_targets(tf_by_key).astype(np.float32, copy=False)

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
        self._handle = None
        self._path = None


def transition_action_from_windows(
    *,
    current_window: WindowRef,
    next_window: WindowRef,
    spec: ActionConditioningSpec,
    raw_reader: RawActionDeltaReader | None = None,
    policy_reader: PolicyStateReader | None = None,
) -> np.ndarray:
    spec.validate()
    if str(spec.action_repr) == "policy_state_delta":
        if policy_reader is None:
            state_curr = policy_state_from_window(
                current_window, obs_len=spec.obs_len, action_keys=spec.action_keys
            )
            state_next = policy_state_from_window(
                next_window, obs_len=spec.obs_len, action_keys=spec.action_keys
            )
        else:
            state_curr = policy_reader.state(
                current_window.hdf5_path,
                int(current_window.t0 + int(spec.obs_len) - 1),
            )
            state_next = policy_reader.state(
                next_window.hdf5_path,
                int(next_window.t0 + int(spec.obs_len) - 1),
            )
        if state_curr.shape != state_next.shape:
            raise ValueError(
                f"Policy state shape mismatch: {state_curr.shape} vs {state_next.shape}"
            )
        return (state_next - state_curr).astype(np.float32, copy=False)
    if str(spec.action_repr) == POLICY_CHUNK_DELTA_REPR:
        if policy_reader is None:
            current_state = policy_state_from_window(
                current_window, obs_len=spec.obs_len, action_keys=spec.action_keys
            )
            future_chunk = _future_policy_chunk_from_window(current_window, spec=spec)
        else:
            current_state = policy_reader.state(
                current_window.hdf5_path,
                int(current_window.t0 + int(spec.obs_len) - 1),
            )
            future_chunk = policy_reader.future_chunk(
                current_window.hdf5_path,
                start=int(current_window.t0 + int(spec.obs_len)),
                length=int(spec.pred_len),
            )
        if future_chunk.ndim != 2:
            raise ValueError(
                f"Expected future chunk with shape [pred_len, action_dim], got {future_chunk.shape}"
            )
        if int(future_chunk.shape[-1]) != int(current_state.shape[0]):
            raise ValueError(
                f"Chunk/state width mismatch: chunk={future_chunk.shape[-1]}"
                f" state={current_state.shape[0]}"
            )
        return (
            (future_chunk - current_state.reshape(1, -1)).reshape(-1).astype(np.float32, copy=False)
        )
    if raw_reader is None:
        raise ValueError("raw_reader is required for hdf5_delta action_repr")
    return raw_reader.delta(current_window.hdf5_path, int(current_window.t0), int(next_window.t0))


def summarize_policy_chunk(
    *,
    current_state: np.ndarray,
    action_chunk: np.ndarray,
    spec: ActionConditioningSpec,
) -> np.ndarray:
    spec.validate()
    current = np.asarray(current_state, dtype=np.float32).reshape(-1)
    chunk = np.asarray(action_chunk, dtype=np.float32)
    if chunk.ndim != 2:
        raise ValueError(
            f"Expected action_chunk with shape [pred_len, action_dim], got {chunk.shape}"
        )
    if str(spec.action_repr) == "policy_state_delta":
        if int(chunk.shape[-1]) != current.shape[0]:
            raise ValueError(
                f"Current/action width mismatch: current={current.shape[0]}"
                f" action={chunk.shape[-1]}"
            )
        return (chunk[-1] - current).astype(np.float32, copy=False)
    if str(spec.action_repr) == POLICY_CHUNK_DELTA_REPR:
        if int(chunk.shape[-1]) != current.shape[0]:
            raise ValueError(
                f"Current/action width mismatch: current={current.shape[0]}"
                f" action={chunk.shape[-1]}"
            )
        return (chunk - current.reshape(1, -1)).reshape(-1).astype(np.float32, copy=False)
    raise ValueError(
        "summarize_policy_chunk currently only supports policy_state_delta "
        "and policy_chunk_delta action_repr"
    )
