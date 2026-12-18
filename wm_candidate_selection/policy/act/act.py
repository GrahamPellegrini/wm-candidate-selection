from __future__ import annotations

import importlib.metadata
from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn as nn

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
    stats_to_device,
)

_LEROBOT_OBS_IMAGES_KEY = "observation.images"


def require_lerobot_runtime() -> dict[str, Any]:
    try:
        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    except Exception as exc:
        raise RuntimeError(
            "Official LeRobot policy runtime is unavailable. Rebuild the Docker image after the "
            "Install the policy extra with a compatible LeRobot runtime."
        ) from exc
    return {
        "FeatureType": FeatureType,
        "PolicyFeature": PolicyFeature,
        "ACTConfig": ACTConfig,
        "ACTPolicy": ACTPolicy,
        "DiffusionConfig": DiffusionConfig,
        "DiffusionPolicy": DiffusionPolicy,
        "lerobot_version": importlib.metadata.version("lerobot"),
    }


@dataclass
class ActPolicyRuntime:
    policy: nn.Module
    optimizer: torch.optim.Optimizer | None
    grad_clip_norm: float
    lerobot_version: str
    backbone_weights: str | None
    image_feature_key: str = IMAGE_FEATURE_KEY

    def normalize_batch(
        self,
        batch: Mapping[str, Any],
        *,
        stats: Mapping[str, torch.Tensor],
        device: torch.device,
        include_action: bool,
    ) -> dict[str, torch.Tensor]:
        image = batch[IMAGE_FEATURE_KEY].to(device, non_blocking=True).float()
        state = batch[OBS_STATE_KEY].to(device, non_blocking=True).float()
        norm_image = mean_std_norm(image, stats["image_mean"], stats["image_std"])
        norm_state = mean_std_norm(state, stats["state_mean"], stats["state_std"])
        out: dict[str, torch.Tensor] = {
            self.image_feature_key: norm_image,
            OBS_STATE_KEY: norm_state,
        }
        if include_action:
            action = batch[ACTION_KEY].to(device, non_blocking=True).float()
            out[ACTION_KEY] = mean_std_norm(action, stats["action_mean"], stats["action_std"])
            out[ACTION_IS_PAD_KEY] = batch[ACTION_IS_PAD_KEY].to(device, non_blocking=True)
        return out

    def denormalize_action(
        self, action: torch.Tensor, stats: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return mean_std_denorm(action, stats["action_mean"], stats["action_std"])

    def policy_family(self) -> str:
        return "act"

    def _lerobot_obs_batch(
        self, batch: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        out = dict(batch)
        image_features = getattr(getattr(self.policy, "config", None), "image_features", None)
        if image_features:
            out[_LEROBOT_OBS_IMAGES_KEY] = [out[key] for key in image_features]
        return out

    def predict_action_chunk_live(
        self,
        normalized_obs_batch: Mapping[str, torch.Tensor],
        *,
        stats: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        pred = self.policy.model(self._lerobot_obs_batch(normalized_obs_batch))[0]
        return self.denormalize_action(pred, stats)

    @torch.no_grad()
    def predict_action_chunk(
        self,
        batch: Mapping[str, Any],
        *,
        stats: Mapping[str, torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        was_training = self.policy.training
        self.policy.eval()
        try:
            norm_obs = self.normalize_batch(batch, stats=stats, device=device, include_action=False)
            pred = self.policy.predict_action_chunk(norm_obs)
        finally:
            if was_training:
                self.policy.train()
        return self.denormalize_action(pred, stats)

    @torch.no_grad()
    def predict_action_candidates(
        self,
        batch: Mapping[str, Any],
        *,
        stats: Mapping[str, torch.Tensor],
        device: torch.device,
        num_candidates: int = 5,
    ) -> torch.Tensor:
        # ACT uses z=0 deterministically at inference time. To get diverse candidates we explicitly
        # sample z ~ N(0, I) for each candidate by injecting it via a forward pre-hook on
        # encoder_latent_input_proj, which receives the zeros tensor before projection.
        was_training = self.policy.training
        self.policy.eval()
        try:
            norm_obs = self.normalize_batch(batch, stats=stats, device=device, include_action=False)
            act_inner = self.policy.model  # inner ACT nn.Module
            z_dim = self.policy.config.latent_dim
            # Infer batch size from any tensor in the normalised obs.
            batch_size = 1
            for v in norm_obs.values():
                if isinstance(v, torch.Tensor):
                    batch_size = v.shape[0]
                    break
                if isinstance(v, list) and v and isinstance(v[0], torch.Tensor):
                    batch_size = v[0].shape[0]
                    break

            z_holder: list[torch.Tensor | None] = [None]

            def _latent_pre_hook(module: torch.nn.Module, args: tuple) -> tuple:
                if z_holder[0] is not None:
                    return (z_holder[0],)
                return args

            hook = act_inner.encoder_latent_input_proj.register_forward_pre_hook(_latent_pre_hook)
            chunks = []
            try:
                for candidate_index in range(num_candidates):
                    # Candidate 0 is the canonical ACT inference action (z=0).
                    # Remaining candidates are policy-only CVAE prior samples.
                    # This yields one frozen pool usable by B1/B2/B3 without a
                    # world-model proposal objective contaminating generation.
                    z_holder[0] = (
                        torch.zeros(batch_size, z_dim, dtype=torch.float32, device=device)
                        if candidate_index == 0
                        else torch.randn(batch_size, z_dim, dtype=torch.float32, device=device)
                    )
                    pred = self.policy.predict_action_chunk(norm_obs)
                    chunks.append(self.denormalize_action(pred, stats))
            finally:
                hook.remove()
        finally:
            if was_training:
                self.policy.train()
        return torch.stack(chunks, dim=0)  # (num_candidates, B, pred_len, action_dim)


def build_act_policy_runtime(
    *,
    state_dim: int,
    action_dim: int,
    image_size: int,
    pred_len: int,
    device: torch.device,
    pretrained_backbone: bool,
    chunk_size: int | None = None,
    kl_weight: float = 10.0,
) -> ActPolicyRuntime:
    runtime = require_lerobot_runtime()
    FeatureType = runtime["FeatureType"]
    PolicyFeature = runtime["PolicyFeature"]
    ACTConfig = runtime["ACTConfig"]
    ACTPolicy = runtime["ACTPolicy"]
    lerobot_version = str(runtime["lerobot_version"])

    input_features = {
        IMAGE_FEATURE_KEY: PolicyFeature(
            type=FeatureType.VISUAL, shape=(3, image_size, image_size)
        ),
        OBS_STATE_KEY: PolicyFeature(type=FeatureType.STATE, shape=(state_dim,)),
    }
    output_features = {
        ACTION_KEY: PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,)),
    }
    backbone_weights = "ResNet18_Weights.IMAGENET1K_V1" if pretrained_backbone else None
    act_cfg = ACTConfig(
        input_features=input_features,
        output_features=output_features,
        chunk_size=int(chunk_size or pred_len),
        n_action_steps=int(pred_len),
        pretrained_backbone_weights=backbone_weights,
        device=str(device),
        kl_weight=float(kl_weight),
    )
    policy = ACTPolicy(act_cfg).to(device)
    opt_cfg = act_cfg.get_optimizer_preset()
    optimizer = opt_cfg.build(policy.get_optim_params())
    return ActPolicyRuntime(
        policy=policy,
        optimizer=optimizer,
        grad_clip_norm=float(opt_cfg.grad_clip_norm),
        lerobot_version=lerobot_version,
        backbone_weights=backbone_weights,
    )


def load_act_policy_runtime(
    checkpoint: Mapping[str, Any],
    *,
    device: torch.device,
) -> tuple[ActPolicyRuntime, NormalizationStats]:
    policy_cfg = dict(checkpoint["policy_config"])
    stats = checkpoint["normalization_stats"]
    if not isinstance(stats, NormalizationStats):
        from wm_candidate_selection.policy.shared.normalization import (
            normalization_stats_from_payload,
        )

        stats = normalization_stats_from_payload(dict(stats))
    runtime = build_act_policy_runtime(
        state_dim=int(policy_cfg["state_dim"]),
        action_dim=int(policy_cfg["action_dim"]),
        image_size=int(policy_cfg["image_size"]),
        pred_len=int(policy_cfg["pred_len"]),
        device=device,
        pretrained_backbone=bool(policy_cfg["pretrained_backbone"]),
        chunk_size=int(policy_cfg["chunk_size"]),
        kl_weight=float(policy_cfg.get("kl_weight", 10.0)),
    )
    runtime.policy.load_state_dict(checkpoint["model_state_dict"])
    runtime.policy.to(device)
    runtime.policy.eval()
    return runtime, stats


def stats_device_dict(stats: NormalizationStats, device: torch.device) -> dict[str, torch.Tensor]:
    return stats_to_device(stats, device)
