from __future__ import annotations

import torch  # Use torch tensors and nn modules for transition modeling.
import torch.nn.functional as F  # Reuse functional losses for concise training code.
from torch import nn  # Build the transition head with standard nn layers.


class ActionConditionedTransition(nn.Module):
    def __init__(
        self, *, latent_dim: int, action_dim: int, mask_dim: int, hidden_dim: int, dropout: float
    ) -> None:
        super().__init__()  # Initialize nn.Module internals before registering layers.
        self.latent_dim = int(latent_dim)  # Persist latent width for checkpoint/runtime validation.
        self.action_dim = int(
            action_dim
        )  # Persist action feature width for checkpoint/runtime validation.
        self.mask_dim = int(
            mask_dim
        )  # Persist mask feature width for checkpoint/runtime validation.
        self.hidden_dim = int(hidden_dim)  # Persist hidden width for checkpoint/runtime validation.
        self.dropout = float(dropout)  # Persist dropout value for checkpoint/runtime validation.

        in_dim = int(
            self.latent_dim + self.action_dim + self.mask_dim
        )  # Build fused input width once for layer definitions.
        self.net = (
            nn.Sequential(  # Keep the transition head intentionally shallow for phase-2 stability.
                nn.Linear(
                    in_dim, self.hidden_dim
                ),  # Project fused latent+action+mask features to hidden space.
                nn.LayerNorm(self.hidden_dim),  # Stabilize optimization across varied task scales.
                nn.GELU(),  # Keep non-linearity smooth for regression-like dynamics modeling.
                nn.Dropout(
                    self.dropout
                ),  # Add light regularization to reduce overfit on repeated episodes.
                nn.Linear(
                    self.hidden_dim, self.hidden_dim
                ),  # Add one extra mixing layer for action-conditioned dynamics.
                nn.GELU(),  # Keep hidden transform non-linear before final projection.
                nn.Linear(
                    self.hidden_dim, self.latent_dim
                ),  # Predict next-latent vector in V-JEPA2 feature space.
            )
        )

    def forward(
        self, latent: torch.Tensor, action: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        fused = torch.cat(
            (latent, action, mask), dim=-1
        )  # Concatenate aligned conditioning channels per sample.
        return self.net(fused)  # Return predicted next latent vector.


def transition_loss(
    pred_next: torch.Tensor, true_next: torch.Tensor, *, cosine_weight: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mse = F.mse_loss(pred_next, true_next)  # Use MSE as primary objective for latent regression.
    cos = (
        1.0 - F.cosine_similarity(pred_next, true_next, dim=-1).mean()
    )  # Penalize directional drift in latent space.
    loss = mse + (
        float(cosine_weight) * cos
    )  # Blend scale and direction terms with configurable weight.
    return (
        loss,
        mse.detach(),
        cos.detach(),
    )  # Return detached components for logging without autograd overhead.
