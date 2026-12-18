"""Historical DexWM wrapper for the frozen image encoder and predictor.

Preserves the original encode/predict interface used by extraction and the
legacy pooled-latent guard. Native checkpoint evaluation uses upstream_runtime.
The external implementation and weights must be installed separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

# DINOv2 ViT-L/14 constants
DINO_PATCH_DIM = 1024
DINO_N_PATCHES_96 = (96 // 14) ** 2
DINO_N_PATCHES_224 = (224 // 14) ** 2


@dataclass
class DexWMConfig:
    """Runtime configuration for the DexWM wrapper."""

    weights_path: str | None = None
    hf_repo_id: str = "facebook/dexwm"
    device: str = "cuda"
    action_dim: int = 18
    pred_len: int = 16
    image_size: int = 224
    freeze_dino: bool = True
    load_cdit: bool = True


class DexWMWrapper(nn.Module):
    """Thin wrapper around the pretrained facebook/dexwm model.

    Loads both the frozen DINOv2-B/14 encoder and the CDiT predictor.
    Provides two entry points:
      encode(image) → (B, N, D)  DINOv2 patch embeddings
      predict(emb, actions, rel_t, prev_emb) → (B, N, D)  goal prediction
    """

    def __init__(self, config: DexWMConfig) -> None:
        super().__init__()
        self.config = config
        self._device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        self._dino: nn.Module
        self._cdit: nn.Module
        self._loaded = False

    def load(self) -> "DexWMWrapper":
        """Lazy-load weights; call once before first use."""
        if self._loaded:
            return self
        self._dino = self._load_dino()
        self._cdit = self._load_cdit() if self.config.load_cdit else _CDiTStub()
        self._loaded = True
        return self

    # --- Public API ---

    @torch.no_grad()
    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """Encode an RGB image to DINOv2 patch embeddings.

        Parameters
        ----------
        image : (B, 3, H, W) float32 in [0, 1]

        Returns
        -------
        (B, N_patches, D_dino)  patch-level features (CLS token excluded)
        """
        assert self._loaded, "Call .load() before .encode()"
        return self._dino_forward(image)

    @torch.no_grad()
    def predict(
        self,
        emb: torch.Tensor,
        actions: torch.Tensor,
        rel_t: torch.Tensor,
        prev_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict goal-state embedding using the CDiT predictor.

        Parameters
        ----------
        emb      : (B, N, D)  current DINOv2 embedding
        actions  : (B, T, action_dim)  action chunk
        rel_t    : (B,)  relative timestep in [0, 1]
        prev_emb : (B, N, D) or None  previous frame embedding

        Returns
        -------
        (B, N, D)  predicted goal-state embedding
        """
        assert self._loaded, "Call .load() before .predict()"
        if prev_emb is None:
            prev_emb = torch.zeros_like(emb)
        raw = self._cdit(emb, actions, rel_t, prev_emb)
        # DexWM forward returns (goal_pred, ...) - take first element
        if isinstance(raw, (tuple, list)):
            return raw[0]
        return raw

    # --- Loading helpers ---

    def _load_dino(self) -> nn.Module:
        try:
            import timm

            dino = timm.create_model(
                "vit_large_patch14_dinov2.lvd142m",
                pretrained=True,
                num_classes=0,
                img_size=int(self.config.image_size),
                dynamic_img_size=True,
            )
        except Exception as exc:
            raise RuntimeError(
                "timm is required for DexWM DINOv2 backbone. Install timm==1.0.19 (see issue #15)."
            ) from exc
        dino = dino.to(self._device)
        if self.config.freeze_dino:
            for param in dino.parameters():
                param.requires_grad_(False)
            dino.eval()
        return dino

    def _load_cdit(self) -> nn.Module:
        if self.config.weights_path is None:
            raise RuntimeError(
                "DexWM predictor requires an explicit local checkpoint path. "
                "Use weights_path or choose encode_only for image extraction."
            )

        weights_path = Path(self.config.weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"[DexWM] ERROR: Checkpoint not found at {weights_path}\n"
                f"Ensure the path is correct and the file exists."
            )

        try:
            payload = torch.load(weights_path, map_location=self._device)
        except Exception as exc:
            raise RuntimeError(
                f"[DexWM] ERROR: Failed to load CDiT weights from {weights_path}: {exc}"
            ) from exc

        # The repo stores either a full model or just state_dict.
        # Try full model first, fall back to state_dict loading.
        if isinstance(payload, nn.Module):
            cdit = payload.to(self._device)
            cdit.eval()
            return cdit

        cdit = self._build_cdit_stub()
        state_dict = payload.get("model", payload.get("state_dict", payload))
        try:
            missing, unexpected = cdit.load_state_dict(state_dict, strict=False)
            if missing:
                print(f"[DexWM] WARNING: CDiT has {len(missing)} missing keys (non-critical)")
        except Exception as exc:
            raise RuntimeError(
                f"[DexWM] ERROR: Failed to load state_dict into CDiT: {exc}"
            ) from exc

        cdit = cdit.to(self._device)
        cdit.eval()
        return cdit

    def _build_cdit_stub(self) -> nn.Module:
        """Attempt to import CDiT from the DexWM source, if available.

        The upstream CDiT constructor has `action_dim` but NOT `pred_len`; only
        pass the intersection of supported keyword arguments.
        """
        try:
            import inspect as _inspect

            from dexwm.model import CDiT

            sig = _inspect.signature(CDiT)
            kwargs: dict = {}
            if "action_dim" in sig.parameters:
                kwargs["action_dim"] = self.config.action_dim
            if "pred_len" in sig.parameters:
                kwargs["pred_len"] = self.config.pred_len
            return CDiT(**kwargs)
        except (ImportError, Exception):
            pass
        # Fallback: identity stub so import chain doesn't crash on environments
        # where DexWM source isn't installed. Scorer will return zero scores.
        print(
            "[DexWM] WARNING: dexwm package not importable and no full model found. "
            "CDiT running as identity stub - scores will be zero. "
            "Install DexWM dependencies (see issue #15)."
        )
        return _CDiTStub()

    def _dino_forward(self, image: torch.Tensor) -> torch.Tensor:
        image = image.to(self._device)
        feats = self._dino.forward_features(image)
        if isinstance(feats, dict):
            # timm ViT returns {"x_norm_patchtokens": ..., "x_norm_clstoken": ...}
            return feats.get(
                "x_norm_patchtokens", feats.get("patch_tokens", list(feats.values())[0])
            )
        # Raw tensor from timm: (B, N+1, D) - strip CLS token
        if feats.dim() == 3:
            return feats[:, 1:, :]
        return feats


class _CDiTStub(nn.Module):
    """Identity stub when DexWM weights/package are unavailable."""

    def forward(self, emb: Any, *args: Any, **kwargs: Any) -> tuple[Any, ...]:
        return (torch.zeros_like(emb),)


# ---------------------------------------------------------------------------
# Convenience loader
# ---------------------------------------------------------------------------


def load_dexwm(
    *,
    weights_path: str | None = None,
    device: str = "cuda",
    action_dim: int = 7,
    pred_len: int = 16,
    image_size: int = 224,
    encode_only: bool = False,
) -> DexWMWrapper:
    cfg = DexWMConfig(
        weights_path=weights_path,
        device=device,
        action_dim=action_dim,
        pred_len=pred_len,
        image_size=image_size,
        load_cdit=not bool(encode_only),
    )
    wrapper = DexWMWrapper(cfg)
    wrapper.load()
    return wrapper
