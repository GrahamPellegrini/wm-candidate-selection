"""Exact global lookup over a caller-supplied training support bank."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch


class ExactGlobalLatentRetriever:
    """Reusable exact squared-L2 retrieval over the global support bank."""

    def __init__(self, entries: Sequence[Any], *, device: torch.device) -> None:
        if not entries:
            raise ValueError("Global retrieval requires at least one support-bank entry")
        self._entries = entries
        self._device = device
        self._latents = torch.from_numpy(
            np.stack([entry.latent for entry in entries], axis=0).astype(np.float32, copy=False)
        ).to(device=device)
        self._latent_norms = torch.sum(self._latents * self._latents, dim=1)

    @torch.inference_mode()
    def select_batch(self, current_latents: np.ndarray, *, topk: int) -> list[list[Any]]:
        queries = torch.as_tensor(
            np.asarray(current_latents, dtype=np.float32),
            dtype=torch.float32,
            device=self._device,
        )
        if queries.ndim != 2 or queries.shape[1] != self._latents.shape[1]:
            raise ValueError(
                f"Expected query shape (N, {self._latents.shape[1]}), got {tuple(queries.shape)}"
            )
        k = min(max(1, int(topk)), int(self._latents.shape[0]))
        distances = (
            torch.sum(queries * queries, dim=1, keepdim=True)
            + self._latent_norms.unsqueeze(0)
            - 2.0 * queries @ self._latents.transpose(0, 1)
        )
        indices = (
            torch.topk(distances, k=k, dim=1, largest=False, sorted=True).indices.cpu().tolist()
        )
        return [[self._entries[int(index)] for index in row] for row in indices]
