# src/data/hdf5_io.py
"""
EgoDex HDF5 read utilities.

What this file does (in 10 seconds):
- Computes episode lengths (T) from a chosen reference dataset (e.g. transforms/rightHand)
- Reads window slices from HDF5 (transforms and optional confidences)

Copyright (c) 2026 University of Malta
Developed by: RSO I Graham Pellegrini
Project: M.AI.ESTRO
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence, Tuple

import h5py
import numpy as np

from wm_candidate_selection.data.indexer import EpisodeRef


def compute_episode_lengths(
    episodes: Sequence[EpisodeRef],
    transform_key: str = "transforms/rightHand",
    fallback_conf_key: str = "confidences/rightHand",
) -> Dict[Tuple[str, str], int]:
    """
    Compute T for each episode.

    Preferred: use `transform_key` length
    Fallback: use `fallback_conf_key` length if transform_key missing
    """
    out: Dict[Tuple[str, str], int] = {}

    for e in episodes:
        h5p = Path(e.hdf5_path)
        with h5py.File(h5p, "r") as f:
            if transform_key in f:
                T = int(f[transform_key].shape[0])
            elif fallback_conf_key in f:
                T = int(f[fallback_conf_key].shape[0])
            else:
                # last resort: pick first dataset with a time dimension
                T = None

                def find_first(name, obj):
                    nonlocal T
                    if T is not None:
                        return
                    if isinstance(obj, h5py.Dataset) and obj.ndim >= 1 and obj.shape[0] > 1:
                        T = int(obj.shape[0])

                f.visititems(find_first)
                if T is None:
                    raise ValueError(f"Could not infer episode length for {h5p}")

        out[(e.task, e.episode_id)] = int(T)

    return out


def read_window(
    hdf5_path: Path,
    key: str,
    t0: int,
    length: int,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """
    Read a contiguous time window from an HDF5 dataset.

    Returns:
      array shaped [length, ...]
    """
    hdf5_path = Path(hdf5_path)
    with h5py.File(hdf5_path, "r") as f:
        if key not in f:
            raise KeyError(f"Missing key '{key}' in {hdf5_path}")
        ds = f[key]
        arr = ds[t0 : t0 + length]
    return np.asarray(arr, dtype=dtype)


def convert_hdf5_extraction_to_numpy(hdf5_dir: Path, output_dir: Path | None = None) -> None:
    """Convert cached window embeddings to frame rows for the V-JEPA2 adapter.

    This is the numerical conversion from the former convergence helper. Mask
    metadata is explicitly empty because no segmentation is present in this cache.
    """
    import json

    hdf5_dir = Path(hdf5_dir)
    output_dir = Path(output_dir) if output_dir is not None else hdf5_dir
    manifest = json.loads((hdf5_dir / "manifest.json").read_text())
    with h5py.File(hdf5_dir / "vjepa2_embeddings.h5", "r") as handle:
        embeddings = np.asarray(handle["embeddings"])
        window_ids = np.asarray(handle["window_ids"])
    if embeddings.ndim != 3 or len(window_ids) != len(embeddings):
        raise ValueError("Expected embeddings [windows, frames, dim] and one ID per window")
    frames_per_window = embeddings.shape[1]
    output_dir.mkdir(parents=True, exist_ok=True)
    flat = embeddings.reshape(-1, embeddings.shape[-1])
    np.save(output_dir / "embeddings.npy", flat)
    with (
        (output_dir / "window_ids.txt").open("w") as ids,
        (output_dir / "conditioning.jsonl").open("w") as conditioning,
    ):
        for window_id in window_ids:
            for frame_idx in range(frames_per_window):
                ids.write(f"{window_id}\n")
                conditioning.write(
                    json.dumps(
                        {
                            "window_id": str(window_id),
                            "frame_index": frame_idx,
                            "mask_summary": {"num_frames": 1, "num_boxes": 0, "num_masks": 0},
                        }
                    )
                    + "\n"
                )
    manifest["conversion_note"] = "Converted from HDF5 format (vjepa2_embeddings.h5)"
    manifest["num_frames_total"] = len(flat)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
