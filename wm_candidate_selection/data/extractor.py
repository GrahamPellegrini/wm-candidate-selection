# src/data/extractor.py
"""
General-purpose data extraction helper for efficient model training.

Extracts features (pixels, keypoints, embeddings) from indexed windows
and caches them in HDF5 format for fast training data loading.

This solves the on-the-fly extraction bottleneck:
  - Before: Per-batch extraction (28-31 sec/batch for DexWM)
  - After:  Pre-computed cache (3+ batches/sec expected)
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

ExtractionType = Literal["pixels", "dexwm_keypoints", "lewm_episodes", "vjepa2_embeddings"]


class DataExtractor:
    """General extraction helper for cached feature computation."""

    def __init__(self, extraction_type: ExtractionType, output_root: Path):
        self.extraction_type = extraction_type
        self.output_root = Path(output_root)
        self.output_root.mkdir(parents=True, exist_ok=True)

    def extraction_dir(self, split_name: str) -> Path:
        """Get extraction directory for a given split."""
        extraction_dir = self.output_root / self.extraction_type / split_name
        extraction_dir.mkdir(parents=True, exist_ok=True)
        return extraction_dir

    def extraction_exists(self, split_name: str) -> bool:
        """Check if extraction already exists for this split."""
        output_dir = self.extraction_dir(split_name)
        manifest = output_dir / "manifest.json"
        data_file = output_dir / f"{self.extraction_type}.h5"
        return manifest.exists() and data_file.exists()

    def extract_pixels(
        self,
        split_name: str,
        windows_pkl: Path | str,
        obs_len: int = 16,
        pred_len: int = 16,
        force: bool = False,
    ) -> Path:
        """Extract raw video frames to HDF5 (placeholder for now)."""
        raise NotImplementedError("Use run_wm_extraction; this legacy helper has no encoder.")

    def extract_dexwm_keypoints(
        self,
        split_name: str,
        windows_pkl: Path | str,
        dexwm_model=None,
        force: bool = False,
    ) -> Path:
        """Extract DexWM keypoints from video frames to HDF5."""
        raise NotImplementedError("Use run_wm_extraction; this legacy helper has no encoder.")

    def extract_vjepa2_embeddings(
        self,
        split_name: str,
        windows_pkl: Path | str,
        vjepa2_model=None,
        embedding_dim: int = 768,
        force: bool = False,
    ) -> Path:
        """Extract V-JEPA2 embeddings from frozen encoder."""
        raise NotImplementedError("Use run_wm_extraction; this legacy helper has no encoder.")

    def extract(
        self,
        split_name: str,
        windows_pkl: Path | str,
        **kwargs,
    ) -> Path:
        """Route to appropriate extraction method based on type."""
        if self.extraction_type == "pixels":
            return self.extract_pixels(split_name, windows_pkl, **kwargs)
        elif self.extraction_type == "dexwm_keypoints":
            return self.extract_dexwm_keypoints(split_name, windows_pkl, **kwargs)
        elif self.extraction_type == "vjepa2_embeddings":
            return self.extract_vjepa2_embeddings(split_name, windows_pkl, **kwargs)
        else:
            raise ValueError(f"Unknown extraction type: {self.extraction_type}")


def check_extraction_ready(
    split_name: str,
    extraction_type: ExtractionType,
    extraction_root: Path,
) -> bool:
    """Check if extraction is already computed for this split."""
    extractor = DataExtractor(extraction_type, extraction_root)
    return extractor.extraction_exists(split_name)
