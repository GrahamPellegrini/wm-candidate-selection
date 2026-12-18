"""Runtime helpers for benchmark-trained upstream DexWM checkpoints.

The benchmark DexWM checkpoints are full facebookresearch/dexwm ``DexWM``
models.  They are not compatible with the legacy ``DexWMWrapper``/``CDiT``
shim in this repository.  This module loads the actual upstream class and
validates the checkpoint/extraction contract before any benchmark code can
claim a DexWM result.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

DEFAULT_DEXWM_REPO = Path("external/dexwm")


@dataclass(frozen=True)
class DexWMCheckpointInfo:
    checkpoint_path: Path
    dataset: str
    backbone_name: str
    hidden_dim: int
    action_dim: int
    depth: int
    num_heads: int
    mlp_ratio: float
    data_num_context: int
    patch_size: int
    input_size: int
    train_steps: int | None
    state_dict_keys: int
    first_weight_shape: tuple[int, ...] | None


def _inject_dexwm_datasets_modules(repo: Path) -> None:
    """Pre-register dexwm's datasets.* into sys.modules before train_wm is imported.

    Inside Docker the HuggingFace `datasets` package is installed and may already
    be cached in sys.modules before add_repo_to_path is called.  When train_wm.py
    then does `from datasets.egodex import EgoDexDataset`, Python looks up
    sys.modules["datasets"] (the HF library), finds no `egodex` submodule, and
    raises ModuleNotFoundError.  Injecting the files directly sidesteps that.
    """
    import importlib.util

    datasets_dir = repo / "datasets"
    for name in (
        "egodex",
        "droid",
        "egodex_and_droid",
        "robocasa_random_movement",
        "augmentations",
    ):
        key = f"datasets.{name}"
        if key in sys.modules:
            continue
        mod_path = datasets_dir / f"{name}.py"
        if not mod_path.exists():
            continue
        spec = importlib.util.spec_from_file_location(key, mod_path)
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        try:
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
        except Exception:
            sys.modules.pop(key, None)


def add_repo_to_path(repo_dir: str | Path = DEFAULT_DEXWM_REPO) -> Path:
    repo = Path(repo_dir)
    if not repo.exists():
        raise FileNotFoundError(f"DexWM repo not found: {repo}")
    repo_s = str(repo)
    if repo_s not in sys.path:
        sys.path.insert(0, repo_s)
    _inject_dexwm_datasets_modules(repo)
    return repo


def load_checkpoint_payload(
    checkpoint_path: str | Path, *, map_location: str | torch.device = "cpu"
) -> dict[str, Any]:
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"DexWM checkpoint not found: {ckpt_path}")
    payload = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(
            f"Expected DexWM checkpoint dict at {ckpt_path}, got {type(payload).__name__}"
        )
    if "args" not in payload or "model" not in payload:
        raise ValueError(f"DexWM checkpoint missing required keys 'args'/'model': {ckpt_path}")
    return payload


def _args_get(args: Any, key: str, default: Any = None) -> Any:
    if isinstance(args, dict):
        return args.get(key, default)
    return getattr(args, key, default)


def strip_orig_mod_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    return {
        (key[len("_orig_mod.") :] if str(key).startswith("_orig_mod.") else key): value
        for key, value in state_dict.items()
    }


def inspect_checkpoint(
    checkpoint_path: str | Path,
    *,
    repo_dir: str | Path = DEFAULT_DEXWM_REPO,
) -> DexWMCheckpointInfo:
    add_repo_to_path(repo_dir)
    from train_wm import get_patch_size_from_backbone  # type: ignore

    payload = load_checkpoint_payload(checkpoint_path, map_location="cpu")
    args = payload["args"]
    model_cfg = dict(_args_get(args, "model", {}) or {})
    data_cfg = dict(_args_get(args, "data", {}) or {})
    patch_size, input_size = get_patch_size_from_backbone(
        str(model_cfg.get("backbone_name", "dinov2"))
    )
    state_dict = strip_orig_mod_prefix(dict(payload["model"]))
    first_shape: tuple[int, ...] | None = None
    if state_dict:
        first_weight = next(iter(state_dict.values()))
        if hasattr(first_weight, "shape"):
            first_shape = tuple(int(x) for x in first_weight.shape)
    return DexWMCheckpointInfo(
        checkpoint_path=Path(checkpoint_path),
        dataset=str(_args_get(args, "dataset", "")),
        backbone_name=str(model_cfg.get("backbone_name", "")),
        hidden_dim=int(model_cfg.get("hidden_dim", 0)),
        action_dim=int(model_cfg.get("action_dim", 0)),
        depth=int(model_cfg.get("depth", 0)),
        num_heads=int(model_cfg.get("num_heads", 0)),
        mlp_ratio=float(model_cfg.get("mlp_ratio", 0.0)),
        data_num_context=int(data_cfg.get("num_context", 0)),
        patch_size=int(patch_size),
        input_size=int(input_size),
        train_steps=(
            None if payload.get("train_steps") is None else int(payload.get("train_steps"))
        ),
        state_dict_keys=len(state_dict),
        first_weight_shape=first_shape,
    )
