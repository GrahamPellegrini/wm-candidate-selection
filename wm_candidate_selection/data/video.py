from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np


def _resize_rgb_frame(frame: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    import cv2

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return cv2.resize(frame_rgb, target_shape)


def extract_frame_range_opencv(
    mp4_path: Path,
    start_idx: int,
    end_exclusive: int,
    target_shape: tuple = (384, 384),
) -> np.ndarray:
    """Extract a contiguous frame range using sequential decode."""
    import cv2

    start_idx = int(start_idx)
    end_exclusive = int(end_exclusive)
    if end_exclusive <= start_idx:
        return np.zeros((0, target_shape[1], target_shape[0], 3), dtype=np.uint8)

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {mp4_path}")

    frames = []
    try:
        if start_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
        for _ in range(start_idx, end_exclusive):
            ok, frame = cap.read()
            if not ok:
                frames.append(np.zeros((target_shape[1], target_shape[0], 3), dtype=np.uint8))
                continue
            frames.append(_resize_rgb_frame(frame, target_shape))
        return np.stack(frames, axis=0).astype(np.uint8)
    finally:
        cap.release()


def extract_frames_opencv(
    mp4_path: Path,
    frame_indices: List[int],
    target_shape: tuple = (384, 384),
) -> np.ndarray:
    """Extract specific frames from an mp4 using OpenCV."""
    import cv2

    if not frame_indices:
        return np.zeros((0, target_shape[1], target_shape[0], 3), dtype=np.uint8)

    unique_sorted = sorted(set(int(idx) for idx in frame_indices))
    if unique_sorted and unique_sorted == list(range(unique_sorted[0], unique_sorted[-1] + 1)):
        contiguous = extract_frame_range_opencv(
            mp4_path=mp4_path,
            start_idx=unique_sorted[0],
            end_exclusive=unique_sorted[-1] + 1,
            target_shape=target_shape,
        )
        frame_dict = {idx: contiguous[pos] for pos, idx in enumerate(unique_sorted)}
        ordered = [frame_dict[int(idx)] for idx in frame_indices]
        return np.stack(ordered, axis=0).astype(np.uint8)

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {mp4_path}")

    frames = []
    try:
        for idx in unique_sorted:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                frames.append(np.zeros((target_shape[1], target_shape[0], 3), dtype=np.uint8))
                continue
            frames.append(_resize_rgb_frame(frame, target_shape))

        frame_dict = {idx: frame for idx, frame in zip(unique_sorted, frames)}
        ordered = [frame_dict[idx] for idx in frame_indices]
        return np.stack(ordered, axis=0).astype(np.uint8)
    finally:
        cap.release()


def get_frame_indices(
    t0: int,
    obs_len: int,
    pred_len: int,
    k_frames: int = 2,
    sampling: str = "even",
) -> List[int]:
    """Compute frame indices for a window."""
    window_len = obs_len + pred_len

    if sampling == "even":
        indices = np.linspace(0, window_len - 1, k_frames, dtype=int)
        return (t0 + indices).tolist()

    if sampling == "last_obs":
        start_idx = max(0, obs_len - k_frames)
        indices = np.arange(start_idx, obs_len, dtype=int)
        if len(indices) < k_frames:
            indices = np.concatenate([np.zeros(k_frames - len(indices), dtype=int), indices])
        return (t0 + indices).tolist()

    if sampling == "mixed":
        k_obs = k_frames // 2
        k_pred = k_frames - k_obs
        obs_indices = np.linspace(0, obs_len - 1, k_obs, dtype=int) if k_obs > 0 else []
        pred_indices = np.linspace(obs_len, window_len - 1, k_pred, dtype=int) if k_pred > 0 else []
        indices = np.concatenate([obs_indices, pred_indices])
        return (t0 + indices).tolist()

    raise ValueError(f"Unknown sampling strategy: {sampling}")
