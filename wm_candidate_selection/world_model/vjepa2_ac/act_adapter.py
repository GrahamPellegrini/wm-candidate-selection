from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from wm_candidate_selection.world_model.vjepa2_ac.ac_model import ActionConditionedTransition


@dataclass(frozen=True)
class AdapterConfig:
    checkpoint: Path
    latent_dim: int
    action_dim: int
    mask_dim: int
    schema_version: str = "wm_candidate_selection.vjepa2_ac_adapter.v2"
    mode: str = "single"
    action_repr: str = "policy_state_delta"
    action_keys: tuple[str, ...] = ()
    obs_len: int = 16
    pred_len: int = 16
    member_checkpoints: tuple[Path, ...] = ()
    uncertainty_method: str = "none"


def load_adapter_config(adapter_json: Path) -> AdapterConfig:
    payload = json.loads(Path(adapter_json).read_text(encoding="utf-8"))
    schema_version = str(payload.get("schema_version", ""))
    if schema_version not in {
        "wm_candidate_selection.vjepa2_ac_adapter.v1",
        "wm_candidate_selection.vjepa2_ac_adapter.v2",
    }:
        raise ValueError(f"Unsupported adapter schema: {payload.get('schema_version')}")
    member_checkpoints = payload.get("member_checkpoints", ())
    if schema_version == "wm_candidate_selection.vjepa2_ac_adapter.v1":
        member_checkpoints = ()
    return AdapterConfig(
        checkpoint=Path(str(payload["checkpoint"])),
        latent_dim=int(payload["latent_dim"]),
        action_dim=int(payload["action_dim"]),
        mask_dim=int(payload["mask_dim"]),
        schema_version=schema_version,
        mode=str(payload.get("mode", "single")),
        action_repr=str(payload.get("action_repr", "policy_state_delta")),
        action_keys=tuple(str(key) for key in payload.get("action_keys", ())),
        obs_len=int(payload.get("obs_len", 16)),
        pred_len=int(payload.get("pred_len", 16)),
        member_checkpoints=tuple(Path(str(path)) for path in member_checkpoints),
        uncertainty_method=str(payload.get("uncertainty_method", "none")),
    )


class ActWorldModelAdapter:
    def __init__(self, *, config: AdapterConfig, device: str = "cuda") -> None:
        self.config = config
        self._device = torch.device(str(device) if torch.cuda.is_available() else "cpu")
        self._models = [self._load_member(path) for path in self._member_paths(config)]

    @staticmethod
    def from_adapter_json(adapter_json: Path, *, device: str = "cuda") -> "ActWorldModelAdapter":
        cfg = load_adapter_config(Path(adapter_json))
        return ActWorldModelAdapter(config=cfg, device=str(device))

    def _member_paths(self, config: AdapterConfig) -> tuple[Path, ...]:
        if config.member_checkpoints:
            return tuple(Path(path) for path in config.member_checkpoints)
        return (Path(config.checkpoint),)

    def _load_member(self, checkpoint_path: Path) -> ActionConditionedTransition:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model_cfg = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
        model = ActionConditionedTransition(
            latent_dim=int(model_cfg.get("latent_dim", self.config.latent_dim)),
            action_dim=int(model_cfg.get("action_dim", self.config.action_dim)),
            mask_dim=int(model_cfg.get("mask_dim", self.config.mask_dim)),
            hidden_dim=int(model_cfg.get("hidden_dim", 512)),
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self._device)
        model.eval()
        return model

    def _as_tensor(self, arr: np.ndarray | list[float], width: int) -> torch.Tensor:
        vec = np.asarray(arr, dtype=np.float32).reshape(-1)
        if int(vec.shape[0]) != int(width):
            raise ValueError(f"Adapter input width mismatch: expected {width}, got {vec.shape[0]}")
        return torch.from_numpy(vec).unsqueeze(0).to(self._device)

    @torch.no_grad()
    def predict_next_latent_batch(
        self, *, latent_t: np.ndarray, action_delta: np.ndarray, mask_vec: np.ndarray
    ) -> np.ndarray:
        pred, _ = self.predict_next_latent_batch_with_uncertainty(
            latent_t=latent_t, action_delta=action_delta, mask_vec=mask_vec
        )
        return pred

    @torch.no_grad()
    def predict_next_latent_batch_with_uncertainty(
        self, *, latent_t: np.ndarray, action_delta: np.ndarray, mask_vec: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        z = np.asarray(latent_t, dtype=np.float32)
        a = np.asarray(action_delta, dtype=np.float32)
        m = np.asarray(mask_vec, dtype=np.float32)
        if z.ndim != 2 or int(z.shape[1]) != int(self.config.latent_dim):
            raise ValueError(
                f"Expected latent_t with shape [N,{self.config.latent_dim}], got {z.shape}"
            )
        if a.ndim != 2 or int(a.shape[1]) != int(self.config.action_dim):
            raise ValueError(
                f"Expected action_delta with shape [N,{self.config.action_dim}], got {a.shape}"
            )
        if m.ndim != 2 or int(m.shape[1]) != int(self.config.mask_dim):
            raise ValueError(
                f"Expected mask_vec with shape [N,{self.config.mask_dim}], got {m.shape}"
            )
        z_t = torch.from_numpy(z).to(self._device)
        a_t = torch.from_numpy(a).to(self._device)
        m_t = torch.from_numpy(m).to(self._device)
        member_preds = [
            model(z_t, a_t, m_t).detach().cpu().numpy().astype(np.float32, copy=False)
            for model in self._models
        ]
        stacked = np.stack(member_preds, axis=0).astype(np.float32, copy=False)
        mean_pred = stacked.mean(axis=0).astype(np.float32, copy=False)
        if int(stacked.shape[0]) <= 1:
            uncertainty = np.zeros((int(stacked.shape[1]),), dtype=np.float32)
        else:
            uncertainty = np.sqrt(
                np.mean(np.square(stacked - mean_pred.reshape(1, *mean_pred.shape)), axis=(0, 2))
            ).astype(np.float32, copy=False)
        return mean_pred, uncertainty

    @torch.no_grad()
    def predict_next_latent(
        self,
        *,
        latent_t: np.ndarray | list[float],
        action_delta: np.ndarray | list[float],
        mask_vec: np.ndarray | list[float],
    ) -> np.ndarray:
        z = self._as_tensor(latent_t, self.config.latent_dim)
        a = self._as_tensor(action_delta, self.config.action_dim)
        m = self._as_tensor(mask_vec, self.config.mask_dim)
        preds = [
            model(z, a, m).squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)
            for model in self._models
        ]
        return np.stack(preds, axis=0).mean(axis=0).astype(np.float32, copy=False)

    @torch.no_grad()
    def build_policy_context(
        self,
        *,
        latent_t: np.ndarray | list[float],
        action_delta: np.ndarray | list[float],
        mask_vec: np.ndarray | list[float],
    ) -> np.ndarray:
        current = np.asarray(latent_t, dtype=np.float32).reshape(-1)
        predicted = self.predict_next_latent(
            latent_t=current, action_delta=action_delta, mask_vec=mask_vec
        )
        delta = predicted - current
        return np.concatenate((current, predicted, delta), axis=0).astype(np.float32, copy=False)
