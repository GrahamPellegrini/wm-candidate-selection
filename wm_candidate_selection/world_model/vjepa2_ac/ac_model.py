from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ActionConditionedTransition(nn.Module):
    def __init__(
        self, *, latent_dim: int, action_dim: int, mask_dim: int, hidden_dim: int, dropout: float
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.mask_dim = int(mask_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)

        in_dim = int(self.latent_dim + self.action_dim + self.mask_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.latent_dim),
        )

    def forward(
        self, latent: torch.Tensor, action: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        fused = torch.cat((latent, action, mask), dim=-1)
        return self.net(fused)


def transition_loss(
    pred_next: torch.Tensor, true_next: torch.Tensor, *, cosine_weight: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mse = F.mse_loss(pred_next, true_next)
    cos = 1.0 - F.cosine_similarity(pred_next, true_next, dim=-1).mean()
    loss = mse + (float(cosine_weight) * cos)
    return loss, mse.detach(), cos.detach()
