from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except Exception:
    torch = None

from wm_candidate_selection.world_model.vjepa2_ac.registry import ModelRegistryEntry


@dataclass(frozen=True)
class Vjepa2RuntimeInfo:
    model_id: str
    loader: str
    hub_repo: str | None
    hub_entrypoint: str | None
    hub_ref: str | None
    torch_home: str | None
    embed_dim: int
    stub_mode: bool
    weight_sha256: str | None = None


class Vjepa2Encoder:
    def __init__(
        self, *, entry: ModelRegistryEntry, device: str, allow_stub: bool, embed_dim: int
    ) -> None:
        self._entry = entry
        self._device = torch.device(device) if torch is not None else str(device)
        self._allow_stub = bool(allow_stub)
        self._requested_embed_dim = int(embed_dim)
        self._model: Any = None
        self._preprocessor: Any = None
        self._stub_mode = False

        self._runtime = self._load_model()

    @property
    def runtime_info(self) -> Vjepa2RuntimeInfo:
        return self._runtime

    def _load_model(self) -> Vjepa2RuntimeInfo:
        torch_home = os.environ.get("TORCH_HOME")
        if torch is None and not self._allow_stub:
            raise RuntimeError("torch is not installed and --allow_stub was not enabled")
        if torch is None and self._allow_stub:
            self._stub_mode = True
            return Vjepa2RuntimeInfo(
                model_id=self._entry.id,
                loader=self._entry.loader,
                hub_repo=self._entry.hub_repo,
                hub_entrypoint=self._entry.hub_entrypoint,
                hub_ref=None,
                torch_home=torch_home,
                embed_dim=int(self._requested_embed_dim),
                stub_mode=True,
            )
        if self._entry.loader != "torch_hub":
            raise ValueError(
                f"Unsupported loader '{self._entry.loader}' for model '{self._entry.id}'"
            )
        if not self._entry.hub_repo or not self._entry.hub_entrypoint:
            raise ValueError(
                f"Model '{self._entry.id}' requires hub_repo and hub_entrypoint in registry"
            )

        if not re.fullmatch(r"[0-9a-f]{40}", self._entry.hub_ref or ""):
            raise ValueError("hub_ref must be a full immutable 40-character commit SHA")
        # PyTorch Hub uses owner/repo:commit (not Git's owner/repo@commit).
        repo_revision = f"{self._entry.hub_repo}:{self._entry.hub_ref}"
        self._weight_digest(required=False)  # Reject a corrupt cache before loading weights.
        try:
            self._model = torch.hub.load(
                repo_or_dir=repo_revision,
                model=self._entry.hub_entrypoint,
                source="github",
                trust_repo=True,
                force_reload=False,
                skip_validation=True,
            )
            if isinstance(self._model, (tuple, list)) and self._model:
                self._model = self._model[0]
            if self._entry.hub_repo == "facebookresearch/vjepa2":
                crop_size = 384 if "384" in str(self._entry.hub_entrypoint) else 256
                self._preprocessor = torch.hub.load(
                    repo_or_dir=repo_revision,
                    model="vjepa2_preprocessor",
                    source="github",
                    trust_repo=True,
                    force_reload=False,
                    skip_validation=True,
                    crop_size=crop_size,
                )
            if hasattr(self._model, "to"):
                self._model = self._model.to(self._device)
            if hasattr(self._model, "eval"):
                self._model.eval()
            embed_dim = self._infer_embed_dim(self._model)
            return Vjepa2RuntimeInfo(
                model_id=self._entry.id,
                loader=self._entry.loader,
                hub_repo=self._entry.hub_repo,
                hub_entrypoint=self._entry.hub_entrypoint,
                hub_ref=self._entry.hub_ref,
                torch_home=torch_home,
                embed_dim=int(embed_dim),
                stub_mode=False,
                weight_sha256=self._weight_digest(required=True),
            )
        except ValueError:
            raise
        except Exception as exc:
            if not self._allow_stub:
                raise RuntimeError(
                    f"V-JEPA2 + action head torch.hub load failed and stub mode is disabled: {exc}"
                ) from exc
            self._stub_mode = True
            return Vjepa2RuntimeInfo(
                model_id=self._entry.id,
                loader=self._entry.loader,
                hub_repo=self._entry.hub_repo,
                hub_entrypoint=self._entry.hub_entrypoint,
                hub_ref=None,
                torch_home=torch_home,
                embed_dim=int(self._requested_embed_dim),
                stub_mode=True,
            )

    def _weight_digest(self, *, required: bool) -> str | None:
        """Fingerprint Hub's cached weight bytes; enforce a supplied SHA-256."""
        expected = self._entry.weight_sha256
        filename = self._entry.weight_filename
        if not filename:
            if expected:
                raise ValueError("weight_sha256 requires weight_filename")
            return None
        if Path(filename).name != filename:
            raise ValueError("weight_filename must be a cache basename")
        path = Path(torch.hub.get_dir()) / "checkpoints" / filename
        if not path.is_file():
            if required and expected:
                raise ValueError("Configured weight SHA-256 cannot be verified: missing cache file")
            return None
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        actual = digest.hexdigest()
        if expected and actual != expected:
            raise ValueError(f"V-JEPA2 weight SHA-256 mismatch: {filename}")
        return actual

    def _infer_embed_dim(self, model: Any) -> int:
        for attr in ("embed_dim", "embedding_dim", "output_dim", "feature_dim"):
            value = getattr(model, attr, None)
            if isinstance(value, int) and value > 0:
                return int(value)
        return int(self._requested_embed_dim)

    def encode_batch(
        self, *, frames_batch: list[np.ndarray], conditioning_texts: list[str]
    ) -> np.ndarray:
        if len(frames_batch) != len(conditioning_texts):
            raise ValueError("frames_batch and conditioning_texts must have identical lengths")
        if self._stub_mode:
            return self._encode_stub(
                frames_batch=frames_batch, conditioning_texts=conditioning_texts
            )

        video_tensor = self._to_video_tensor(frames_batch)
        with torch.no_grad():
            output = self._run_model(
                video_tensor=video_tensor, conditioning_texts=conditioning_texts
            )
        embeddings = self._to_embeddings_array(output, batch_size=len(frames_batch))
        return embeddings

    def _to_video_tensor(self, frames_batch: list[np.ndarray]) -> torch.Tensor:
        if torch is None:
            raise RuntimeError("torch is required for non-stub V-JEPA2 encoding")
        tensors: list[torch.Tensor] = []
        tubelet_size = max(1, int(getattr(self._model, "tubelet_size", 1) or 1))
        for frames in frames_batch:
            arr = np.asarray(frames)
            if arr.ndim != 4 or arr.shape[-1] != 3:
                raise ValueError(f"Expected frames shape (T,H,W,3), got {arr.shape}")
            if arr.shape[0] < tubelet_size:
                pad = np.repeat(arr[-1:, ...], repeats=tubelet_size - arr.shape[0], axis=0)
                arr = np.concatenate([arr, pad], axis=0)
            remainder = arr.shape[0] % tubelet_size
            if remainder != 0:
                pad = np.repeat(arr[-1:, ...], repeats=tubelet_size - remainder, axis=0)
                arr = np.concatenate([arr, pad], axis=0)
            if self._preprocessor is not None:
                views = self._preprocessor(arr.astype(np.uint8, copy=False))
                if not isinstance(views, list) or not views:
                    raise RuntimeError("V-JEPA2 preprocessor returned no views")
                t = views[0]
                if not isinstance(t, torch.Tensor):
                    t = torch.as_tensor(t)
                t = t.contiguous().float()
            else:
                t = (
                    torch.from_numpy(arr.astype(np.float32, copy=False) / 255.0)
                    .permute(3, 0, 1, 2)
                    .contiguous()
                )
            if t.ndim != 4:
                raise RuntimeError(
                    f"Expected preprocessed clip to have 4 dims (C,T,H,W), got {tuple(t.shape)}"
                )
            tensors.append(t)
        batch = torch.stack(tensors, dim=0)
        return batch.to(self._device)

    def _run_model(self, *, video_tensor: torch.Tensor, conditioning_texts: list[str]) -> Any:
        if self._preprocessor is not None:
            return self._model(video_tensor)
        method = getattr(self._model, "encode_video", None)
        if callable(method):
            return method(video_tensor)

        method = getattr(self._model, "encode", None)
        if callable(method):
            try:
                return method(video_tensor, conditioning_texts)
            except TypeError:
                return method(video_tensor)

        method = getattr(self._model, "forward", None)
        if callable(method):
            try:
                return method(video_tensor, conditioning_texts)
            except TypeError:
                return method(video_tensor)

        if callable(self._model):
            try:
                return self._model(video_tensor, conditioning_texts)
            except TypeError:
                return self._model(video_tensor)

        raise RuntimeError("Loaded V-JEPA2 model does not expose a supported inference interface")

    def _to_embeddings_array(self, output: Any, batch_size: int) -> np.ndarray:
        candidate = output
        if isinstance(candidate, dict):
            for key in ("embeddings", "features", "last_hidden_state", "x"):
                if key in candidate:
                    candidate = candidate[key]
                    break
        if isinstance(candidate, (tuple, list)) and candidate:
            candidate = candidate[0]

        if torch is not None and isinstance(candidate, torch.Tensor):
            tensor = candidate.detach().float().cpu()
            if tensor.ndim == 1:
                tensor = tensor.unsqueeze(0)
            if tensor.ndim > 2:
                reduce_dims = tuple(range(1, tensor.ndim - 1))
                if reduce_dims:
                    tensor = tensor.mean(dim=reduce_dims)
                if tensor.ndim > 2:
                    tensor = tensor.reshape(tensor.shape[0], -1)
            arr = tensor.numpy().astype(np.float32, copy=False)
        else:
            arr = np.asarray(candidate, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.ndim > 2:
                arr = arr.reshape(arr.shape[0], -1)

        if arr.shape[0] != batch_size:
            raise RuntimeError(
                f"Model output batch mismatch: expected {batch_size}, got {arr.shape[0]}"
            )
        return arr

    def _encode_stub(
        self, *, frames_batch: list[np.ndarray], conditioning_texts: list[str]
    ) -> np.ndarray:
        out = np.zeros((len(frames_batch), int(self._runtime.embed_dim)), dtype=np.float32)
        for idx, (frames, text) in enumerate(zip(frames_batch, conditioning_texts)):
            arr = np.asarray(frames, dtype=np.float32)
            frame_mean = float(arr.mean()) if arr.size else 0.0
            frame_std = float(arr.std()) if arr.size else 0.0
            seed_payload = f"{frame_mean:.6f}|{frame_std:.6f}|{text}".encode("utf-8")
            seed = int(hashlib.sha256(seed_payload).hexdigest()[:16], 16)
            rng = np.random.default_rng(seed)
            out[idx] = rng.standard_normal(int(self._runtime.embed_dim), dtype=np.float32)
        return out
