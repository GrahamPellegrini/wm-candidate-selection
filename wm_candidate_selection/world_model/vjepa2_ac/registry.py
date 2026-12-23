from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelRegistryEntry:
    id: str
    provider: str
    source_url: str
    license: str
    license_url: str
    allowed_use: list[str]
    default_for_repo: bool
    notes: str
    loader: str
    hub_repo: str | None = None
    hub_entrypoint: str | None = None
    hub_ref: str | None = None
    weight_filename: str | None = None
    weight_sha256: str | None = None


def _read_registry_yaml(path: Path) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    payload = yaml.safe_load(text)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid model registry format: expected mapping at root ({path})")
    return payload


def _normalize_allowed_use(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [token.strip() for token in value.split(",") if token.strip()]
    return []


def load_model_registry(path: Path) -> dict[str, ModelRegistryEntry]:
    payload = _read_registry_yaml(path)
    models = payload.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError(f"Invalid model registry: 'models' must be a non-empty list ({path})")

    required = {
        "id",
        "provider",
        "source_url",
        "license",
        "license_url",
        "allowed_use",
        "default_for_repo",
        "notes",
    }

    out: dict[str, ModelRegistryEntry] = {}
    for raw in models:
        if not isinstance(raw, dict):
            raise ValueError("Invalid model registry: each model entry must be a mapping")
        missing = sorted(required - set(raw.keys()))
        if missing:
            raise ValueError(f"Invalid model registry entry: missing required keys {missing}")

        allowed_use = _normalize_allowed_use(raw.get("allowed_use"))
        if not allowed_use:
            raise ValueError(
                f"Invalid model registry entry '{raw.get('id')}': allowed_use must not be empty"
            )

        entry = ModelRegistryEntry(
            id=str(raw["id"]),
            provider=str(raw["provider"]),
            source_url=str(raw["source_url"]),
            license=str(raw["license"]),
            license_url=str(raw["license_url"]),
            allowed_use=allowed_use,
            default_for_repo=bool(raw["default_for_repo"]),
            notes=str(raw["notes"]),
            loader=str(raw.get("loader", "torch_hub")),
            hub_repo=str(raw.get("hub_repo")) if raw.get("hub_repo") is not None else None,
            hub_entrypoint=str(raw.get("hub_entrypoint"))
            if raw.get("hub_entrypoint") is not None
            else None,
            hub_ref=str(raw.get("hub_ref")) if raw.get("hub_ref") is not None else None,
            weight_filename=raw.get("weight_filename"),
            weight_sha256=raw.get("weight_sha256"),
        )
        if entry.id in out:
            raise ValueError(f"Duplicate model registry id: {entry.id}")
        out[entry.id] = entry

    return out


def get_default_model_id(registry: dict[str, ModelRegistryEntry]) -> str:
    defaults = [entry.id for entry in registry.values() if entry.default_for_repo]
    if len(defaults) != 1:
        raise ValueError(
            f"Model registry must define exactly one default model, found {len(defaults)}"
        )
    return defaults[0]


def get_registry_entry(
    registry: dict[str, ModelRegistryEntry], model_id: str
) -> ModelRegistryEntry:
    if model_id not in registry:
        raise KeyError(f"Model '{model_id}' is not present in config/models.yaml")
    return registry[model_id]


def assert_allowed_use(entry: ModelRegistryEntry, required_use: str) -> None:
    required = str(required_use).strip()
    if required not in entry.allowed_use:
        raise PermissionError(
            f"Model '{entry.id}' is not allowed for usage context '{required}'. "
            f"Allowed contexts: {entry.allowed_use}"
        )
