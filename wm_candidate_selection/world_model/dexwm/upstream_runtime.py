"""Run the external DexWM model on patch tokens and action candidates."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .checkpoint import (
    DEFAULT_DEXWM_REPO,
    _args_get,
    add_repo_to_path,
    inspect_checkpoint,
    load_checkpoint_payload,
    strip_orig_mod_prefix,
)


def _make_sparse_sdpa_flex():
    """Return a flex_attention replacement exploiting CDiT eval-mode sparsity.

    In CDiT eval mode both masks are trivially sparse: only the last ``num_tokens``
    query positions produce non-zero output.  We detect which mask type we have by
    testing two representative (q_idx, kv_idx) pairs and dispatch to a targeted SDPA
    call that touches only the relevant token slice, giving ~200x speedup over the
    math_attention fallback used when flex_attention is called outside torch.compile.
    """
    import torch.nn.functional as F

    def _sparse_flex(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_mask=None, **kwargs
    ) -> torch.Tensor:
        if block_mask is None:
            return F.scaled_dot_product_attention(q, k, v)

        T = q.shape[2]
        mask_mod = block_mask.mask_mod  # functools.partial wrapping blockwise_*_mask_eval

        # Extract num_tokens from the partial keywords (default 196 for DexWM 224px images)
        num_tokens: int = int(getattr(mask_mod, "keywords", {}).get("num_tokens", 196))

        output = torch.zeros_like(q)
        q_last = q[:, :, T - num_tokens :, :]  # (B, H, num_tokens, D)

        # Detect mask type: spatial = last token attends to last token; temporal = last to first
        last_idx = torch.tensor(T - 1)
        is_spatial = bool(mask_mod(0, 0, last_idx, last_idx))

        if is_spatial:
            # spatial_eval: last frame attends only to itself
            k_sub = k[:, :, T - num_tokens :, :]
            v_sub = v[:, :, T - num_tokens :, :]
        else:
            # temporal_eval: last frame attends to all prior frames
            k_sub = k[:, :, : T - num_tokens, :]
            v_sub = v[:, :, : T - num_tokens, :]

        output[:, :, T - num_tokens :, :] = F.scaled_dot_product_attention(q_last, k_sub, v_sub)
        return output

    return _sparse_flex


class UpstreamDexWMRuntime:
    """Thin runtime around the real upstream ``models.model.DexWM`` class."""

    def __init__(
        self,
        *,
        checkpoint_path: str | Path,
        repo_dir: str | Path = DEFAULT_DEXWM_REPO,
        device: str | torch.device = "cuda",
    ) -> None:
        self.repo_dir = add_repo_to_path(repo_dir)
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.info = inspect_checkpoint(self.checkpoint_path, repo_dir=self.repo_dir)
        self.model = self._load_model()

    def _load_model(self) -> torch.nn.Module:
        import models.model as _dexwm_model_mod  # type: ignore
        from models.model import DexWM  # type: ignore

        # Use sparse attention without requiring a compiler toolchain. This exploits
        # CDiT eval-mode masks: only the last `num_tokens` queries do any computation.
        if not getattr(_dexwm_model_mod.flex_attention, "_candidate_selection_patched", False):
            _dexwm_model_mod.flex_attention = _make_sparse_sdpa_flex()
            _dexwm_model_mod.flex_attention._candidate_selection_patched = True  # type: ignore[attr-defined]

        payload = load_checkpoint_payload(self.checkpoint_path, map_location="cpu")
        args = payload["args"]
        model_cfg = dict(_args_get(args, "model", {}) or {})
        data_cfg = dict(_args_get(args, "data", {}) or {})
        patch_size, num_patches = self.info.patch_size, self.info.input_size
        kwargs: dict[str, Any] = {
            "backbone_name": str(model_cfg.get("backbone_name", "dinov2")),
            "num_patches": int(num_patches),
            "patch_size": int(patch_size),
            "action_dim": int(model_cfg.get("action_dim", 132)),
            "hidden_dim": int(model_cfg.get("hidden_dim", 1024)),
            "depth": int(model_cfg.get("depth", 32)),
            "num_heads": int(model_cfg.get("num_heads", 16)),
            "mlp_ratio": float(model_cfg.get("mlp_ratio", 2.0)),
            "num_context": int(data_cfg.get("num_context", 8)),
            "is_eval": True,
            "use_gradient_checkpointing": False,
            "num_keypoints": 12,
            "do_compile": False,
        }
        signature = inspect.signature(DexWM)
        kwargs = {key: value for key, value in kwargs.items() if key in signature.parameters}
        model = DexWM(**kwargs)
        missing, unexpected = model.load_state_dict(
            strip_orig_mod_prefix(dict(payload["model"])), strict=True
        )
        if missing or unexpected:
            raise RuntimeError(
                f"DexWM checkpoint/state mismatch: missing={len(missing)} "
                f"unexpected={len(unexpected)}"
            )
        model.to(self.device)
        model.eval()
        return model

    @torch.inference_mode()
    def encode_frames(self, frames: np.ndarray | torch.Tensor) -> torch.Tensor:
        frames_t = torch.as_tensor(frames, dtype=torch.float32, device=self.device)
        if frames_t.ndim != 5:
            raise ValueError(
                f"Expected frames shape (B,T,H,W,3) or (B,T,3,H,W), got {tuple(frames_t.shape)}"
            )
        if frames_t.shape[-1] == 3:
            frames_t = frames_t.permute(0, 1, 4, 2, 3).contiguous()
        if float(frames_t.max().detach().cpu()) > 2.0:
            frames_t = frames_t / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=frames_t.dtype, device=self.device).view(
            1, 1, 3, 1, 1
        )
        std = torch.tensor([0.229, 0.224, 0.225], dtype=frames_t.dtype, device=self.device).view(
            1, 1, 3, 1, 1
        )
        frames_t = (frames_t - mean) / std
        return self.model.encode_image(frames_t)

    @torch.inference_mode()
    def forward_from_emb(
        self,
        patch_tokens: np.ndarray | torch.Tensor,
        actions: np.ndarray | torch.Tensor,
        rel_t: np.ndarray | torch.Tensor,
        action_diff: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run CDiT forward pass on pre-extracted patch tokens.

        Supports two action formats:
          - Legacy (action_dim=132): actions shape (B, steps, 88, 3) with action_diff=False
          - SE3-18D (action_dim=18): actions shape (B, steps, 18) with action_diff=True

        If action_diff is None (default), it is inferred from the action tensor shape:
          - 4D → legacy, action_diff=False
          - 3D → SE3-18D, action_diff=True
        """
        tokens_t = torch.as_tensor(patch_tokens, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        rel_t_t = torch.as_tensor(np.asarray(rel_t).copy(), device=self.device)
        if tokens_t.ndim != 4:
            raise ValueError(f"Expected patch_tokens shape (B,T,P,D), got {tuple(tokens_t.shape)}")
        if rel_t_t.ndim != 2:
            raise ValueError(f"Expected rel_t shape (B,steps), got {tuple(rel_t_t.shape)}")

        # Infer action format from shape
        if action_diff is None:
            action_diff = actions_t.ndim == 3
        if action_diff:
            if actions_t.ndim != 3:
                raise ValueError(
                    "Expected flat actions shape (B,steps,action_dim), "
                    f"got {tuple(actions_t.shape)}"
                )
        else:
            if actions_t.ndim != 4 or actions_t.shape[-2:] != (88, 3):
                raise ValueError(
                    f"Expected actions shape (B,steps,88,3), got {tuple(actions_t.shape)}"
                )

        return self.model.forward_from_emb(tokens_t, actions_t, rel_t_t, action_diff=action_diff)

    @torch.inference_mode()
    def score_action_candidates(
        self,
        patch_tokens: np.ndarray | torch.Tensor,
        action_candidates: np.ndarray | torch.Tensor,
        rel_t: np.ndarray | torch.Tensor,
        support_latents: np.ndarray,
        action_diff: bool = True,
    ) -> np.ndarray:
        """Score candidates causally using CDiT prediction vs a support bank.

        Args:
            patch_tokens: (1, 1, P, D) observation-only patch embeddings
            action_candidates: (B, steps, action_dim) action chunks to score
            rel_t: (1, steps) relative timesteps
            support_latents: (M, D) mean-pooled DINOv2 embeddings from training bank
            action_diff: True for 18D SE3 format; False for legacy 88×3 format

        Returns:
            (B,) float32 scores (higher = better); score = -distance to nearest support
        """
        tokens_t = torch.as_tensor(patch_tokens, dtype=torch.float32, device=self.device)
        candidates_t = torch.as_tensor(action_candidates, dtype=torch.float32, device=self.device)
        rel_t_t = torch.as_tensor(np.asarray(rel_t).copy(), device=self.device)
        support_t = torch.as_tensor(support_latents, dtype=torch.float32, device=self.device)

        if tokens_t.ndim != 4 or tokens_t.shape[0] != 1 or tokens_t.shape[1] != 1:
            raise ValueError(
                "Causal DexWM scoring requires observation-only tokens with shape (1,1,P,D), "
                f"got {tuple(tokens_t.shape)}"
            )
        if candidates_t.ndim != 3 or candidates_t.shape[1] != int(self.info.data_num_context):
            raise ValueError(
                f"Expected candidate actions (B,{self.info.data_num_context},A), "
                f"got {tuple(candidates_t.shape)}"
            )
        if support_t.ndim != 2 or support_t.shape[0] < 1:
            raise ValueError(
                f"Expected non-empty support latents (M,D), got {tuple(support_t.shape)}"
            )

        B = candidates_t.shape[0]
        # DexWM was trained with num_context+1 token slots. Repeating the final
        # observed frame supplies shape-compatible context without exposing any
        # held-out future image. Candidate actions remain the only varying input.
        causal_tokens = tokens_t.expand(1, int(self.info.data_num_context) + 1, -1, -1)
        tokens_b = causal_tokens.expand(B, *causal_tokens.shape[1:])
        rel_t_b = rel_t_t.expand(B, *rel_t_t.shape[1:])

        pred, _, _, _, _ = self.model.forward_from_emb(
            tokens_b, candidates_t, rel_t_b, action_diff=action_diff
        )  # (B, T, P, D)

        # Eval-mode CDiT predicts the final token slot. Rank its mean-pooled
        # latent by proximity to training-only support states.
        pred_mean = pred[:, -1].mean(dim=1)
        distances = torch.cdist(pred_mean.float(), support_t.float())
        return (-distances.min(dim=1).values).detach().cpu().numpy().astype(np.float32, copy=False)
