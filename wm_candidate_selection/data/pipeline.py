# src/data/pipeline.py
"""
Canonical DataLoader builder for EgoDex window training.

What this file does (in 10 seconds):
- Loads WindowRef list from a windows.pkl file
- Builds EgoDexWindowDataset + DataLoader (optionally task-balanced)
- Returns (dataloader, info) for consistent reuse across:
  semantic aligner, world model, visuomotor policy, eval, smoke tests

Copyright (c) 2026 University of Malta
Developed by: RSO I Graham Pellegrini
Project: M.AI.ESTRO
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

if TYPE_CHECKING:
    from torch.utils.data import DataLoader


class PickleCompatibilityUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        # Old indices are local trusted pickle files; remap their former package names.
        for prefix in ("wact.", ""):
            for package in ("data", "policy"):
                old = prefix + package + "."
                if module.startswith(old):
                    module = "wm_candidate_selection." + module[len(prefix) :]
                    return super().find_class(module, name)
        return super().find_class(module, name)


def load_windows(windows_pkl: str | Path):
    windows_p = Path(windows_pkl)
    if not windows_p.exists():
        raise FileNotFoundError(f"windows_pkl not found: {windows_p}")
    with windows_p.open("rb") as f:
        unpickler = PickleCompatibilityUnpickler(f)
        windows = unpickler.load()
    return windows


def build_egodex_dataloader(
    *,
    windows_pkl: str | Path,
    batch_size: int = 8,
    obs_len: int = 16,
    pred_len: int = 16,
    transform_key: str = "transforms/rightHand",
    confidence_key: Optional[str] = None,
    num_workers: int = 2,
    pin_memory: bool = False,
    drop_last: bool = False,
    # sampling
    task_balanced: bool = False,
    epoch_samples: Optional[int] = None,
    sampler_seed: int = 0,
    replacement: bool = True,
    # meta
    return_meta: bool = True,
) -> Tuple[DataLoader, Dict[str, Any]]:
    """
    Build the canonical EgoDex DataLoader.

    Returns:
      dl: torch DataLoader
      info: dict with details (num_windows, sampling mode, task_counts, etc.)
    """
    from torch.utils.data import DataLoader

    from wm_candidate_selection.data.dataset import EgoDexWindowDataset, egodex_collate
    from wm_candidate_selection.data.sampler import make_task_balanced_sampler

    windows = load_windows(windows_pkl)

    ds = EgoDexWindowDataset(
        windows=windows,
        obs_len=obs_len,
        pred_len=pred_len,
        transform_key=transform_key,
        confidence_key=confidence_key,
        return_meta=return_meta,
    )

    sampler = None
    shuffle = True
    task_counts = None

    if task_balanced:
        sampler, task_counts = make_task_balanced_sampler(
            windows=windows,
            num_samples=epoch_samples,
            replacement=replacement,
            seed=sampler_seed,
        )
        shuffle = False  # DataLoader forbids shuffle when sampler is set

    dl = DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=shuffle,
        sampler=sampler,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        drop_last=bool(drop_last),
        collate_fn=egodex_collate,
    )

    info: Dict[str, Any] = {
        "windows_pkl": str(Path(windows_pkl)),
        "num_windows": len(windows),
        "batch_size": int(batch_size),
        "obs_len": int(obs_len),
        "pred_len": int(pred_len),
        "transform_key": transform_key,
        "confidence_key": confidence_key,
        "num_workers": int(num_workers),
        "task_balanced": bool(task_balanced),
        "epoch_samples": int(epoch_samples) if epoch_samples is not None else None,
        "sampler_seed": int(sampler_seed),
        "replacement": bool(replacement),
        "task_counts": task_counts,
    }
    return dl, info
