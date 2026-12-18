"""Diffusion Transformer (DP-T) temporal backbone.

Implements the Transformer variant of Diffusion Policy (Chi et al. 2023).
LeRobot's built-in DiffusionPolicy uses a UNet backbone only (see GitHub
issue #14). This module provides the Transformer replacement so EgoDex benchmark can
train and evaluate DP-T without waiting for upstream support.

Architecture (Chi et al. 2023, Diffusion-T):
  obs_cond  ──► obs_projector ──► (B, D_cond)
  timestep  ──► sinusoidal + linear ──► (B, D_cond)
  noisy_action ──► token_embed + pos_enc ──► (B, T, D_model)

  N × TransformerDecoderLayer(
        tgt  = noisy_action_tokens,
        memory = [obs_cond + time_cond] broadcast to (B, 2, D_model)
  )

  output_proj ──► (B, T, action_dim)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor


class _SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, t: Tensor) -> Tensor:
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=device) / (half - 1))
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([args.sin(), args.cos()], dim=-1)


class DiffusionTransformerModel(nn.Module):
    """Transformer noise model for Diffusion Policy (DP-T).

    Parameters
    ----------
    action_dim : int
        Dimension of each action step (flattened SE(3) target).
    pred_len : int
        Number of prediction steps (chunk horizon).
    obs_dim : int
        Dimension of the flattened observation conditioning vector
        (image features + proprioceptive state concatenated).
    d_model : int
        Internal transformer embedding dimension.
    n_heads : int
        Number of attention heads in each TransformerDecoderLayer.
    n_layers : int
        Number of stacked TransformerDecoderLayer blocks.
    d_cond : int
        Dimension of the combined (obs + timestep) conditioning vector
        before being broadcast as transformer memory.
    dropout : float
        Dropout probability inside transformer layers.
    """

    def __init__(
        self,
        *,
        action_dim: int,
        pred_len: int,
        obs_dim: int,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 6,
        d_cond: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.action_dim = int(action_dim)
        self.pred_len = int(pred_len)
        self.d_model = int(d_model)
        self.d_cond = int(d_cond)

        # Timestep conditioning
        self.time_emb = _SinusoidalPosEmb(int(d_cond))
        self.time_proj = nn.Sequential(
            nn.Linear(d_cond, d_cond),
            nn.Mish(),
            nn.Linear(d_cond, d_cond),
        )

        # Observation conditioning
        self.obs_proj = nn.Linear(int(obs_dim), int(d_cond))

        # Noisy action token embedding + fixed positional encoding
        self.action_embed = nn.Linear(int(action_dim), int(d_model))
        pos = torch.zeros(1, int(pred_len), int(d_model))
        positions = torch.arange(int(pred_len)).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, int(d_model), 2).float() * (-math.log(10000.0) / int(d_model))
        )
        pos[0, :, 0::2] = torch.sin(positions * div)
        pos[0, :, 1::2] = torch.cos(positions * div[: int(d_model) // 2])
        self.register_buffer("pos_enc", pos)

        # Memory projection: map (B, 2, d_cond) → (B, 2, d_model)
        self.memory_proj = nn.Linear(int(d_cond), int(d_model))

        # Transformer decoder stack
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=int(d_model),
            nhead=int(n_heads),
            dim_feedforward=int(d_model) * 4,
            dropout=float(dropout),
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=int(n_layers))

        # Output projection
        self.out_proj = nn.Linear(int(d_model), int(action_dim))

    def forward(self, noisy_action: Tensor, timestep: Tensor, obs_cond: Tensor) -> Tensor:
        """Predict the denoised (or epsilon) action sequence.

        Parameters
        ----------
        noisy_action : (B, T, action_dim)
        timestep     : (B,) integer diffusion timestep
        obs_cond     : (B, obs_dim) flattened observation conditioning

        Returns
        -------
        (B, T, action_dim)  predicted denoised action or noise epsilon
        """
        # Build conditioning memory: shape (B, 2, d_model)
        t_emb = self.time_proj(self.time_emb(timestep))  # (B, d_cond)
        o_emb = self.obs_proj(obs_cond)  # (B, d_cond)
        cond = torch.stack([t_emb, o_emb], dim=1)  # (B, 2, d_cond)
        memory = self.memory_proj(cond)  # (B, 2, d_model)

        # Tokenise noisy actions with positional encoding
        tgt = self.action_embed(noisy_action) + self.pos_enc  # (B, T, d_model)

        # Transformer decode
        out = self.transformer(tgt=tgt, memory=memory)  # (B, T, d_model)

        return self.out_proj(out)  # (B, T, action_dim)
