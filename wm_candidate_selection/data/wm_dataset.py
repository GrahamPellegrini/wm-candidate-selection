"""Shared world-model extracted dataset.

Provides a Dataset that reads from pre-extracted memmaps produced by
wm_extraction.run_wm_extraction() and returns the same batches each model's
training loop expects ; dispatching on model_type.

DexWM branch:
    Reads frames (uint8) + annotations from memmap, applies image transforms
    and optional augmentation, recomputes keypoint heatmaps on-the-fly from
    stored (u,v) coordinates.  Returns the same 6-tuple as EgoDexDataset so
    the upstream train_wm.py training loop requires no changes.

V-JEPA2 branch:
    Reads from the existing emb.npy memmap + transition-pair index and returns
    (z_curr, action, mask, z_next) ; same as TransitionDataset in
    vjepa2_ac/trainer.py.  This makes the V-JEPA2 path first-class here for
    a single import point, though the vjepa2_ac trainer can still use
    TransitionDataset directly.

Usage (DexWM):
    from wm_candidate_selection.data.wm_dataset import ExtractedWMDataset
    ds = ExtractedWMDataset(extraction_dir, model_type="dexwm", augment=True)
    loader = DataLoader(ds, batch_size=16, num_workers=8, pin_memory=True,
                        persistent_workers=True)
    for frames, actions, rel_t, heatmaps, valid_kp, meta in loader:
        ...  # same interface as EgoDexDataset
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset

# ─── Heatmap generation (GPU-free, mirrors EgoDex belief map) ─────────────────


def _make_heatmap(u: float, v: float, width: int, height: int, sigma: int = 2) -> np.ndarray:
    """Single-keypoint Gaussian belief map on CPU.  Returns (H, W) float32."""
    out = np.zeros((height, width), dtype=np.float32)
    pu, pv = int(round(u)), int(round(v))
    w = sigma * 2
    if pu - w >= 0 and pu + w + 1 < width and pv - w >= 0 and pv + w + 1 < height:
        for i in range(pu - w, pu + w + 1):
            for j in range(pv - w, pv + w + 1):
                out[j, i] = np.exp(-((i - pu) ** 2 + (j - pv) ** 2) / (2.0 * sigma**2))
    return out


def _make_heatmaps(uv_kps: np.ndarray, valid_kp: np.ndarray, width: int, height: int) -> np.ndarray:
    """Batch heatmap generation.

    Args:
        uv_kps:   (num_kp, 2) float32 pixel coordinates
        valid_kp: (num_kp,) float32 validity mask
        width:    image width
        height:   image height

    Returns:
        (num_kp, height, width) float32
    """
    num_kp = uv_kps.shape[0]
    out = np.zeros((num_kp, height, width), dtype=np.float32)
    for k in range(num_kp):
        if float(valid_kp[k]) > 0.5:
            out[k] = _make_heatmap(float(uv_kps[k, 0]), float(uv_kps[k, 1]), width, height)
    return out


# ─── DexWM augmentation (mirrors EgoDexDataset aug pipeline) ──────────────────


def _build_dexwm_aug():
    import torchvision.transforms.v2 as transforms

    return transforms.Compose(
        [
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.5),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.5),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def _build_dexwm_norm():
    import torchvision.transforms.v2 as transforms

    return transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


# ─── Shared dataset ───────────────────────────────────────────────────────────


class ExtractedWMDataset(Dataset):
    """Dataset backed by pre-extracted memmaps; dispatches on model_type.

    Args:
        extraction_dir: output_dir passed to run_wm_extraction()
        model_type:     "dexwm" | "vjepa2_ac" | "vjepa2_no_ac"
        augment:        enable training augmentation (DexWM only)
        limit:          optional cap on dataset length
    """

    def __init__(
        self,
        extraction_dir: Path | str,
        model_type: Literal["dexwm", "dexwm_frames", "dexwm_features", "vjepa2_ac", "vjepa2_no_ac"],
        augment: bool = False,
        limit: int | None = None,
    ) -> None:
        self.extraction_dir = Path(extraction_dir)
        # Normalise alias
        self.model_type = "dexwm_frames" if model_type == "dexwm" else model_type
        self.augment = augment

        manifest_path = self.extraction_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Extraction manifest not found: {manifest_path}. "
                f"Run data.wm_extraction.run_wm_extraction() first."
            )
        self._manifest = json.loads(manifest_path.read_text())

        if self.model_type == "dexwm_frames":
            self._init_dexwm(limit)
        elif self.model_type == "dexwm_features":
            self._init_dexwm_features(limit)
        elif self.model_type in ("vjepa2_ac", "vjepa2_no_ac"):
            self._init_vjepa2(limit)
        else:
            raise ValueError(f"Unknown model_type: {model_type!r}")

    # ── DexWM initialisation ──────────────────────────────────────────────────

    def _init_dexwm(self, limit: int | None) -> None:
        N = int(self._manifest["num_windows"])
        self._N = min(N, limit) if limit is not None else N
        self._T = int(self._manifest["T"])
        self._steps = int(self._manifest["steps"])
        self._img_h = int(self._manifest.get("img_height", 224))
        self._img_w = int(self._manifest.get("img_width", 392))
        self._num_kp = int(self._manifest.get("num_hand_tip_keys", 12))

        self._frames = np.load(self.extraction_dir / "frames.npy", mmap_mode="r")
        self._actions = np.load(self.extraction_dir / "actions.npy", mmap_mode="r")
        self._uv_kps = np.load(self.extraction_dir / "uv_kps.npy", mmap_mode="r")
        self._valid_kp = np.load(self.extraction_dir / "valid_kp.npy", mmap_mode="r")
        self._rel_t = np.load(self.extraction_dir / "rel_t.npy", mmap_mode="r")

        self._aug = _build_dexwm_aug() if self.augment else None
        self._norm = _build_dexwm_norm()

    def _getitem_dexwm(self, idx: int) -> tuple:
        # Load from memmap (zero-copy view → explicit copy to avoid tensor aliasing)
        frames_u8 = np.array(self._frames[idx], copy=True)  # (T, H, W, 3) uint8
        actions_np = np.array(self._actions[idx], copy=True)  # (steps, num_kp+2, 3)
        uv_kps_np = np.array(self._uv_kps[idx], copy=True)  # (steps, 12, 2)
        valid_kp_np = np.array(self._valid_kp[idx], copy=True)  # (steps, 12)
        rel_t_np = np.array(self._rel_t[idx], copy=True)  # (steps,)

        # Convert frames: uint8 HWC → float32 CHW, apply aug/norm
        # Shape: (T, H, W, 3) uint8 → (T, 3, H, W) float32 in [0,1]
        frames_t = torch.from_numpy(frames_u8).float() / 255.0
        frames_t = frames_t.permute(0, 3, 1, 2)  # (T, 3, H, W)
        if self._aug is not None:
            frames_t = self._aug(frames_t)
        else:
            frames_t = self._norm(frames_t)

        # Actions: mirrors EgoDexDataset output (steps, num_all_kp+2, 3)
        # The upstream model receives this and calls prepare_actions internally
        actions_t = torch.from_numpy(actions_np)  # (steps, num_kp+2, 3)

        # rel_t: mirrors EgoDexDataset (steps,) int array
        rel_t_t = rel_t_np  # numpy array, same as upstream

        # Heatmaps: (steps, num_hand_tip_kp, H, W) float32
        heatmaps = np.zeros((self._steps, self._num_kp, self._img_h, self._img_w), dtype=np.float32)
        for step in range(self._steps):
            heatmaps[step] = _make_heatmaps(
                uv_kps_np[step], valid_kp_np[step], self._img_w, self._img_h
            )
        heatmaps_t = torch.from_numpy(heatmaps)

        valid_kp_t = torch.from_numpy(valid_kp_np)  # (steps, 12)

        metadata = {"extracted": True, "row": idx}
        return frames_t, actions_t, rel_t_t, heatmaps_t, valid_kp_t, metadata

    # ── DexWM Phase 3: patch token initialisation ─────────────────────────────

    def _init_dexwm_features(self, limit: int | None) -> None:
        N = int(self._manifest["num_windows"])
        self._N = min(N, limit) if limit is not None else N
        self._T = int(self._manifest["T"])
        self._steps = int(self._manifest["steps"])
        self._num_patches = int(self._manifest.get("num_patches", 448))
        self._patch_dim = int(self._manifest.get("patch_dim", 1024))
        self._num_kp = 12

        self._tokens = np.load(self.extraction_dir / "patch_tokens.npy", mmap_mode="r")

        # Auto-detect 18D SE3 wrist action format (shape N, steps, 18).
        # Falls back to legacy full-body positions (shape N, steps, 88, 3) if not present.
        wrist_se3_path = self.extraction_dir / "actions_wrist_se3.npy"
        if wrist_se3_path.exists():
            self._actions = np.load(wrist_se3_path, mmap_mode="r")
            self._flat_actions = True
        else:
            self._actions = np.load(self.extraction_dir / "actions.npy", mmap_mode="r")
            self._flat_actions = False

        self._uv_kps = np.load(self.extraction_dir / "uv_kps.npy", mmap_mode="r")
        self._valid_kp = np.load(self.extraction_dir / "valid_kp.npy", mmap_mode="r")
        self._rel_t = np.load(self.extraction_dir / "rel_t.npy", mmap_mode="r")

        self._img_h = int(self._manifest.get("img_height", 224))
        self._img_w = int(self._manifest.get("img_width", 392))

    def _getitem_dexwm_features(self, idx: int) -> tuple:
        """Returns patch tokens instead of raw frames.

        patch_tokens: (T, 448, 1024) float16 → float32 at runtime
        Caller (train_wm.py) must use model.forward_from_emb() to skip DINOv2.

        When self._flat_actions is True (18D SE3 wrist format), actions have
        shape (steps, 18) and are passed through with action_diff=True in training.
        When False (legacy format), actions have shape (steps, 88, 3).
        """
        tokens_np = np.array(self._tokens[idx], dtype=np.float32, copy=True)  # (T, 448, 1024)
        actions_np = np.array(self._actions[idx], copy=True)  # (steps, 18) or (steps, 88, 3)
        uv_kps_np = np.array(self._uv_kps[idx], copy=True)
        valid_kp_np = np.array(self._valid_kp[idx], copy=True)
        rel_t_np = np.array(self._rel_t[idx], copy=True)

        tokens_t = torch.from_numpy(tokens_np)  # (T, 448, 1024) float32
        actions_t = torch.from_numpy(actions_np)  # (steps, 18) or (steps, 88, 3)
        rel_t_t = rel_t_np

        heatmaps = np.zeros((self._steps, self._num_kp, self._img_h, self._img_w), dtype=np.float32)
        for step in range(self._steps):
            heatmaps[step] = _make_heatmaps(
                uv_kps_np[step], valid_kp_np[step], self._img_w, self._img_h
            )
        heatmaps_t = torch.from_numpy(heatmaps)
        valid_kp_t = torch.from_numpy(valid_kp_np)

        metadata = {"extracted_features": True, "row": idx}
        # First element is patch_tokens (not raw frames); train_wm.py detects type
        return tokens_t, actions_t, rel_t_t, heatmaps_t, valid_kp_t, metadata

    # ── V-JEPA2 initialisation ────────────────────────────────────────────────

    def _init_vjepa2(self, limit: int | None) -> None:
        # V-JEPA2 extraction output uses the existing bundle format
        # (emb.npy + pairs loaded via load_transition_bundle)
        emb_path = self.extraction_dir / "emb.npy"
        if not emb_path.exists():
            raise FileNotFoundError(
                f"V-JEPA2 embedding file not found: {emb_path}. "
                "Run the vjepa2_ac extraction pipeline first."
            )
        self._embeddings = np.load(emb_path, mmap_mode="r")
        # Pairs are stored alongside the embeddings in the extraction directory
        self._pairs = self._load_vjepa2_pairs()
        if limit is not None:
            self._pairs = self._pairs[:limit]
        self._N = len(self._pairs)

    def _load_vjepa2_pairs(self):
        from wm_candidate_selection.world_model.vjepa2_ac.training_io import TransitionPair

        pairs_path = self.extraction_dir / "transition_pairs.jsonl"
        if not pairs_path.exists():
            raise FileNotFoundError(
                f"Transition pairs file not found: {pairs_path}. "
                "V-JEPA2 extraction must produce transition_pairs.jsonl alongside emb.npy."
            )
        pairs = []
        with pairs_path.open() as fh:
            for line in fh:
                row = json.loads(line)
                pairs.append(
                    TransitionPair(
                        idx_curr=int(row["idx_curr"]),
                        idx_next=int(row["idx_next"]),
                        action_vec=np.array(row["action_vec"], dtype=np.float32),
                        mask_vec=np.array(row.get("mask_vec", [1.0]), dtype=np.float32),
                    )
                )
        return pairs

    def _getitem_vjepa2(self, idx: int) -> dict:
        pair = self._pairs[idx]
        z_curr = np.array(self._embeddings[int(pair.idx_curr)], dtype=np.float32, copy=True)
        z_next = np.array(self._embeddings[int(pair.idx_next)], dtype=np.float32, copy=True)
        return {
            "z_curr": torch.from_numpy(z_curr),
            "action": torch.from_numpy(np.asarray(pair.action_vec, dtype=np.float32)),
            "mask": torch.from_numpy(np.asarray(pair.mask_vec, dtype=np.float32)),
            "z_next": torch.from_numpy(z_next),
        }

    # ── Shared Dataset interface ──────────────────────────────────────────────

    def __len__(self) -> int:
        return self._N

    def __getitem__(self, idx: int):
        if self.model_type == "dexwm_frames":
            return self._getitem_dexwm(idx)
        elif self.model_type == "dexwm_features":
            return self._getitem_dexwm_features(idx)
        else:
            return self._getitem_vjepa2(idx)

    @property
    def manifest(self) -> dict:
        return self._manifest
