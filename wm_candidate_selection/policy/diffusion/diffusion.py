"""DiffusionPolicyRuntime. Transformer-backbone Diffusion Policy (DP-T).

Wraps DiffusionTransformerModel with a DDIM noise scheduler and a
ResNet-18 observation encoder, implementing the PolicyRuntime protocol
so DP-T can slot into any guard runner or training loop that accepts ACT.

Architecture overview:
  image (B, 3, H, W) ──► ResNetObsEncoder ──► (B, obs_feat_dim)
  state (B, state_dim) ──────────────────────► concat
                                               (B, obs_feat_dim + state_dim) = obs_cond
  obs_cond ──► DiffusionTransformerModel ──► denoised action (B, T, action_dim)

Noise schedule: linear beta schedule (Chi et al. 2023), DDIM inference.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from wm_candidate_selection.policy.diffusion.diffusion_transformer import DiffusionTransformerModel
from wm_candidate_selection.policy.shared.constants import (
    ACTION_IS_PAD_KEY,
    ACTION_KEY,
    IMAGE_FEATURE_KEY,
    OBS_STATE_KEY,
)
from wm_candidate_selection.policy.shared.normalization import (
    NormalizationStats,
    mean_std_denorm,
    mean_std_norm,
)

# ---------------------------------------------------------------------------
# Observation encoder
# ---------------------------------------------------------------------------


class _ResNetObsEncoder(nn.Module):
    """Extracts a fixed-dim observation feature from an RGB image + state.

    Image branch: pretrained ResNet-18 → AdaptiveAvgPool → linear → (B, obs_feat_dim)
    State is left raw; caller concatenates image feat + state → obs_cond.
    """

    def __init__(
        self,
        *,
        obs_feat_dim: int = 512,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        # Drop the final FC layer; keep avgpool which outputs (B, 512, 1, 1)
        self.encoder = nn.Sequential(*list(backbone.children())[:-1])
        resnet_out = 512
        self.proj = nn.Linear(resnet_out, obs_feat_dim)

    def forward(self, image: Tensor) -> Tensor:
        """image: (B, 3, H, W) → (B, obs_feat_dim)"""
        feat = self.encoder(image).flatten(1)  # (B, 512)
        return self.proj(feat)  # (B, obs_feat_dim)


# ---------------------------------------------------------------------------
# DDIM noise scheduler
# ---------------------------------------------------------------------------


class _DDIMScheduler:
    """Minimal DDIM scheduler (Song et al. 2020) with linear beta schedule.

    Holds the pre-computed alpha/sqrt tables on the specified device and
    provides a single `ddim_step` method for the reverse process.
    """

    def __init__(
        self,
        *,
        num_train_timesteps: int = 100,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        device: torch.device,
    ) -> None:
        self.T = num_train_timesteps
        betas = torch.linspace(beta_start, beta_end, num_train_timesteps, device=device)
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)  # ᾱ_t
        self.alphas_cumprod_prev = torch.cat(
            [torch.ones(1, device=device), self.alphas_cumprod[:-1]], dim=0
        )

    def ddim_step(
        self,
        model_output: Tensor,  # predicted epsilon from noise model
        t: int,  # current timestep index
        x_t: Tensor,  # noisy sample at timestep t
        t_prev: int | None = None,  # previous timestep in subsampled schedule (None → t-1)
        eta: float = 0.0,  # DDIM eta (0 = deterministic)
    ) -> Tensor:
        """One reverse DDIM step: x_t → x_{t_prev}.

        For subsampled DDIM (num_inference_steps < num_train_timesteps), pass
        t_prev explicitly; otherwise ac_prev defaults to alphas_cumprod[t-1].
        """
        ac = self.alphas_cumprod[t]
        if t_prev is None:
            ac_prev = self.alphas_cumprod_prev[t]
        elif t_prev < 0:
            ac_prev = torch.ones(1, device=ac.device, dtype=ac.dtype)
        else:
            ac_prev = self.alphas_cumprod[t_prev]

        # Predict x_0 from epsilon prediction
        x0_pred = (x_t - (1.0 - ac).sqrt() * model_output) / ac.sqrt().clamp(min=1e-8)
        x0_pred = x0_pred.clamp(-1.0, 1.0)

        sigma = eta * ((1.0 - ac_prev) / (1.0 - ac)).sqrt() * (1.0 - ac / ac_prev).sqrt()
        dir_xt = (1.0 - ac_prev - sigma**2).sqrt() * model_output
        noise = sigma * torch.randn_like(x_t) if eta > 0.0 else 0.0
        return ac_prev.sqrt() * x0_pred + dir_xt + noise

    def sample_timesteps(self, batch_size: int, device: torch.device) -> Tensor:
        return torch.randint(0, self.T, (batch_size,), device=device)

    def add_noise(self, x0: Tensor, noise: Tensor, t: Tensor) -> Tensor:
        """Forward diffusion: q(x_t | x_0) for arbitrary batch timesteps t."""
        ac = self.alphas_cumprod[t]  # (B,)
        shape = ac.shape + (1,) * (x0.ndim - 1)  # broadcast
        return ac.reshape(shape).sqrt() * x0 + (1.0 - ac.reshape(shape)).sqrt() * noise


# ---------------------------------------------------------------------------
# DiffusionPolicyRuntime
# ---------------------------------------------------------------------------


@dataclass
class DiffusionPolicyRuntime:
    """PolicyRuntime for Diffusion Policy with Transformer backbone (DP-T).

    Attributes
    ----------
    obs_encoder : _ResNetObsEncoder
        Image encoder shared between training and inference.
    noise_model : DiffusionTransformerModel
        The Transformer noise model (takes noisy actions + cond → epsilon).
    scheduler : _DDIMScheduler
        Noise schedule / DDIM reverse sampler.
    optimizer : torch.optim.Optimizer | None
        Set during training; None at inference time.
    grad_clip_norm : float
    num_inference_steps : int
        Number of DDIM steps at inference (default 10).
    action_dim : int
    pred_len : int
    candidate_noise_seed : int
        Root seed for deterministic per-candidate initial noise.
    """

    obs_encoder: _ResNetObsEncoder
    noise_model: DiffusionTransformerModel
    scheduler: _DDIMScheduler
    optimizer: torch.optim.Optimizer | None
    grad_clip_norm: float
    num_inference_steps: int
    action_dim: int
    pred_len: int
    image_feature_key: str = IMAGE_FEATURE_KEY
    #: Root seed for per-candidate deterministic noise. Combined with window_id and
    #: candidate index so a pool reproduces regardless of batching or K.
    candidate_noise_seed: int = 42

    # --- PolicyRuntime protocol ---

    def policy_family(self) -> str:
        return "diffusion_transformer"

    def normalize_batch(
        self,
        batch: Mapping[str, Any],
        *,
        stats: Mapping[str, Tensor],
        device: torch.device,
        include_action: bool,
    ) -> dict[str, Tensor]:
        image = batch[IMAGE_FEATURE_KEY].to(device, non_blocking=True).float()
        state = batch[OBS_STATE_KEY].to(device, non_blocking=True).float()
        norm_image = mean_std_norm(image, stats["image_mean"], stats["image_std"])
        norm_state = mean_std_norm(state, stats["state_mean"], stats["state_std"])
        out: dict[str, Tensor] = {
            IMAGE_FEATURE_KEY: norm_image,
            OBS_STATE_KEY: norm_state,
        }
        if include_action:
            action = batch[ACTION_KEY].to(device, non_blocking=True).float()
            out[ACTION_KEY] = mean_std_norm(action, stats["action_mean"], stats["action_std"])
            out[ACTION_IS_PAD_KEY] = batch[ACTION_IS_PAD_KEY].to(device, non_blocking=True)
        return out

    def denormalize_action(self, action: Tensor, stats: Mapping[str, Tensor]) -> Tensor:
        return mean_std_denorm(action, stats["action_mean"], stats["action_std"])

    @torch.no_grad()
    def predict_action_chunk(
        self,
        batch: Mapping[str, Any],
        *,
        stats: Mapping[str, Tensor],
        device: torch.device,
    ) -> Tensor:
        was_training_enc = self.obs_encoder.training
        was_training_mdl = self.noise_model.training
        self.obs_encoder.eval()
        self.noise_model.eval()
        try:
            norm_obs = self.normalize_batch(batch, stats=stats, device=device, include_action=False)
            obs_cond = self._build_obs_cond(norm_obs)
            action = self._ddim_sample(obs_cond, device=device)
        finally:
            if was_training_enc:
                self.obs_encoder.train()
            if was_training_mdl:
                self.noise_model.train()
        return self.denormalize_action(action, stats)

    @torch.no_grad()
    def predict_action_candidates(
        self,
        batch: Mapping[str, Any],
        *,
        stats: Mapping[str, Tensor],
        device: torch.device,
        num_candidates: int,
        window_ids: Sequence[str] | None = None,
    ) -> Tensor:
        """Sample independent denoising chains for world-model candidate scoring.

        Returns a tensor shaped ``(num_candidates, batch, pred_len, action_dim)``.

        Passing ``window_ids`` keys each candidate's initial noise on
        ``(candidate_noise_seed, window_id, candidate_index)``, which makes the pool
        independent of batch size, worker count, window order and K. Without it the noise
        comes from the global RNG in batch order and only reproduces under identical
        conditions.
        """
        if int(num_candidates) < 1:
            raise ValueError(f"num_candidates must be >= 1, got {num_candidates}")

        was_training_enc = self.obs_encoder.training
        was_training_mdl = self.noise_model.training
        self.obs_encoder.eval()
        self.noise_model.eval()
        try:
            norm_obs = self.normalize_batch(batch, stats=stats, device=device, include_action=False)
            obs_cond = self._build_obs_cond(norm_obs)
            samples = [
                self.denormalize_action(
                    self._ddim_sample(
                        obs_cond,
                        device=device,
                        noise_keys=(
                            None
                            if window_ids is None
                            else [(str(wid), candidate_index) for wid in window_ids]
                        ),
                    ),
                    stats,
                )
                for candidate_index in range(int(num_candidates))
            ]
        finally:
            if was_training_enc:
                self.obs_encoder.train()
            if was_training_mdl:
                self.noise_model.train()
        return torch.stack(samples, dim=0)

    # --- Training helpers ---

    def compute_loss(
        self,
        norm_obs: Mapping[str, Tensor],
        device: torch.device,
    ) -> Tensor:
        """DDPM training loss: predict epsilon from noisy action at random t."""
        obs_cond = self._build_obs_cond(norm_obs)
        B = obs_cond.shape[0]
        action_gt = norm_obs[ACTION_KEY]  # (B, T, action_dim)
        noise = torch.randn_like(action_gt)
        t = self.scheduler.sample_timesteps(B, device)
        noisy_action = self.scheduler.add_noise(action_gt, noise, t)
        pred_noise = self.noise_model(noisy_action, t, obs_cond)  # (B, T, action_dim)
        # Mask padding tokens out of loss
        if ACTION_IS_PAD_KEY in norm_obs:
            pad_mask = norm_obs[ACTION_IS_PAD_KEY].unsqueeze(-1)  # (B, T, 1)
            loss = ((pred_noise - noise) ** 2 * (~pad_mask)).sum() / (~pad_mask).sum().clamp(min=1)
        else:
            loss = ((pred_noise - noise) ** 2).mean()
        return loss

    # --- Internal helpers ---

    def _build_obs_cond(self, norm_obs: Mapping[str, Tensor]) -> Tensor:
        """Encode image + state into obs_cond vector for the noise model."""
        img_feat = self.obs_encoder(norm_obs[IMAGE_FEATURE_KEY])  # (B, obs_feat_dim)
        state = norm_obs[OBS_STATE_KEY]  # (B, state_dim)
        return torch.cat([img_feat, state], dim=-1)  # (B, obs_feat_dim + state_dim)

    def _initial_noise(
        self,
        batch_size: int,
        device: torch.device,
        noise_keys: Sequence[tuple[str, int]] | None = None,
    ) -> Tensor:
        """Draw the initial DDIM noise, optionally from per-sample deterministic streams.

        With ``eta=0.0`` the reverse process is deterministic, so this noise is the *only*
        stochasticity in a candidate. Drawing it from the global RNG in batch order means a
        pool is reproducible only if seed, batch size, worker count, window order and K all
        match -- in particular a K=8 pool shares nothing with the first 8 of a K=20 pool.
        Keying each sample on (window_id, candidate_index) instead makes a candidate a pure
        function of its identity, so prefixes nest exactly.
        """
        shape = (batch_size, self.pred_len, self.action_dim)
        if noise_keys is None:
            return torch.randn(*shape, device=device)
        if len(noise_keys) != batch_size:
            raise ValueError(f"noise_keys has {len(noise_keys)} entries for batch of {batch_size}")
        rows = []
        for window_id, candidate_index in noise_keys:
            digest = hashlib.sha256(
                f"{self.candidate_noise_seed}|{window_id}|{int(candidate_index)}".encode("utf-8")
            ).digest()
            generator = torch.Generator(device="cpu")
            generator.manual_seed(int.from_bytes(digest[:8], "big") % (2**63 - 1))
            rows.append(
                torch.randn(
                    1, self.pred_len, self.action_dim, generator=generator, dtype=torch.float32
                )
            )
        return torch.cat(rows, dim=0).to(device)

    def _ddim_sample(
        self,
        obs_cond: Tensor,
        device: torch.device,
        noise_keys: Sequence[tuple[str, int]] | None = None,
    ) -> Tensor:
        """Run DDIM reverse process to sample a denoised action chunk."""
        B = obs_cond.shape[0]
        x = self._initial_noise(B, device, noise_keys=noise_keys)

        # Evenly-spaced timestep subset for DDIM (Song et al. 2020 subsampling)
        step_ratio = self.scheduler.T // self.num_inference_steps
        timesteps = list(reversed(range(0, self.scheduler.T, step_ratio)))[
            : self.num_inference_steps
        ]

        for i, t_idx in enumerate(timesteps):
            t_prev_idx = timesteps[i + 1] if i + 1 < len(timesteps) else -1
            t_batch = torch.full((B,), t_idx, device=device, dtype=torch.long)
            eps = self.noise_model(x, t_batch, obs_cond)
            x = self.scheduler.ddim_step(eps, t_idx, x, t_prev=t_prev_idx, eta=0.0)

        return x  # (B, T, action_dim). normalized action


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------


def build_diffusion_runtime(
    *,
    state_dim: int,
    action_dim: int,
    image_size: int,
    pred_len: int,
    device: torch.device,
    obs_feat_dim: int = 512,
    d_model: int = 256,
    n_heads: int = 4,
    n_layers: int = 6,
    d_cond: int = 256,
    dropout: float = 0.1,
    num_train_timesteps: int = 100,
    num_inference_steps: int = 10,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    pretrained_backbone: bool = True,
    candidate_noise_seed: int = 42,
) -> DiffusionPolicyRuntime:
    obs_encoder = _ResNetObsEncoder(obs_feat_dim=obs_feat_dim, pretrained=pretrained_backbone).to(
        device
    )
    obs_dim = obs_feat_dim + state_dim
    noise_model = DiffusionTransformerModel(
        action_dim=action_dim,
        pred_len=pred_len,
        obs_dim=obs_dim,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_cond=d_cond,
        dropout=dropout,
    ).to(device)
    scheduler = _DDIMScheduler(num_train_timesteps=num_train_timesteps, device=device)
    params = list(obs_encoder.parameters()) + list(noise_model.parameters())
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)
    return DiffusionPolicyRuntime(
        obs_encoder=obs_encoder,
        noise_model=noise_model,
        scheduler=scheduler,
        optimizer=optimizer,
        grad_clip_norm=1.0,
        num_inference_steps=num_inference_steps,
        action_dim=action_dim,
        pred_len=pred_len,
        candidate_noise_seed=int(candidate_noise_seed),
    )


def load_diffusion_runtime(
    checkpoint: Mapping[str, Any],
    *,
    device: torch.device,
    candidate_noise_seed: int = 42,
) -> tuple[DiffusionPolicyRuntime, NormalizationStats]:
    cfg = dict(checkpoint["policy_config"])
    stats = checkpoint["normalization_stats"]
    if not isinstance(stats, NormalizationStats):
        from wm_candidate_selection.policy.shared.normalization import (
            normalization_stats_from_payload,
        )

        stats = normalization_stats_from_payload(dict(stats))
    runtime = build_diffusion_runtime(
        state_dim=int(cfg["state_dim"]),
        action_dim=int(cfg["action_dim"]),
        image_size=int(cfg["image_size"]),
        pred_len=int(cfg["pred_len"]),
        device=device,
        obs_feat_dim=int(cfg.get("obs_feat_dim", 512)),
        d_model=int(cfg.get("d_model", 256)),
        n_heads=int(cfg.get("n_heads", 4)),
        n_layers=int(cfg.get("n_layers", 6)),
        d_cond=int(cfg.get("d_cond", 256)),
        dropout=float(cfg.get("dropout", 0.1)),
        num_train_timesteps=int(cfg.get("num_train_timesteps", 100)),
        num_inference_steps=int(cfg.get("num_inference_steps", 10)),
        pretrained_backbone=bool(cfg.get("pretrained_backbone", True)),
        candidate_noise_seed=int(candidate_noise_seed),
    )
    runtime.obs_encoder.load_state_dict(checkpoint["obs_encoder_state_dict"])
    runtime.noise_model.load_state_dict(checkpoint["noise_model_state_dict"])
    runtime.obs_encoder.to(device).eval()
    runtime.noise_model.to(device).eval()
    runtime.optimizer = None
    return runtime, stats
