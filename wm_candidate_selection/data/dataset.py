# src/data/dataset.py
"""
PyTorch Dataset + collation for EgoDex window training.

What this file does (in 10 seconds):
- Provides EgoDexWindowDataset: maps WindowRef -> (obs_tf, tgt_tf, optional confidences)
- Provides egodex_collate: makes DataLoader batching consistent

Copyright (c) 2026 University of Malta
Developed by: RSO I Graham Pellegrini
Project: M.AI.ESTRO
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from wm_candidate_selection.data.hdf5_io import read_window
from wm_candidate_selection.data.indexer import WindowRef


class EgoDexWindowDataset(Dataset):
    def __init__(
        self,
        windows: Sequence[WindowRef],
        obs_len: int,
        pred_len: int,
        transform_key: str = "transforms/rightHand",
        confidence_key: Optional[str] = None,
        return_meta: bool = True,
    ):
        self.windows = list(windows)
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.transform_key = transform_key
        self.confidence_key = confidence_key
        self.return_meta = bool(return_meta)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        w = self.windows[idx]
        t0 = int(w.t0)

        obs_tf = read_window(w.hdf5_path, self.transform_key, t0, self.obs_len, dtype=np.float32)
        tgt_tf = read_window(
            w.hdf5_path, self.transform_key, t0 + self.obs_len, self.pred_len, dtype=np.float32
        )

        out: Dict[str, Any] = {
            "obs_tf": torch.from_numpy(obs_tf),
            "tgt_tf": torch.from_numpy(tgt_tf),
        }

        if self.confidence_key is not None:
            obs_conf = read_window(
                w.hdf5_path, self.confidence_key, t0, self.obs_len, dtype=np.float32
            )
            tgt_conf = read_window(
                w.hdf5_path, self.confidence_key, t0 + self.obs_len, self.pred_len, dtype=np.float32
            )
            out["obs_conf"] = torch.from_numpy(obs_conf)
            out["tgt_conf"] = torch.from_numpy(tgt_conf)

        if self.return_meta:
            out["meta"] = {
                "task": w.task,
                "episode_id": w.episode_id,
                "t0": int(w.t0),
                "T": int(w.T),
                "hdf5_path": str(w.hdf5_path),
                "mp4_path": str(w.mp4_path),
            }

        return out


def egodex_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate a list of EgoDexWindowDataset outputs into a batch dict.
    """
    out: Dict[str, Any] = {}
    out["obs_tf"] = torch.stack([b["obs_tf"] for b in batch], dim=0)
    out["tgt_tf"] = torch.stack([b["tgt_tf"] for b in batch], dim=0)

    if "obs_conf" in batch[0]:
        out["obs_conf"] = torch.stack([b["obs_conf"] for b in batch], dim=0)
        out["tgt_conf"] = torch.stack([b["tgt_conf"] for b in batch], dim=0)

    if "meta" in batch[0]:
        out["meta"] = [b["meta"] for b in batch]

    return out
