from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_path(key: str, default: str) -> Path:
    return Path(os.environ.get(key) or default).expanduser().resolve()


@dataclass(frozen=True)
class BenchmarkPaths:
    """Portable roots with optional environment overrides and YAML configuration."""

    project_root: Path
    data_root: Path
    runs_root: Path
    cache_root: Path

    @classmethod
    def from_env(cls) -> "BenchmarkPaths":
        return cls(
            project_root=_env_path("PROJECT_ROOT", "."),
            data_root=_env_path("DATA_ROOT", "data"),
            runs_root=_env_path("OUTPUT_ROOT", "runs"),
            cache_root=_env_path("CACHE_ROOT", "cache"),
        )

    @classmethod
    def from_config(cls, config_path: Path | str) -> "BenchmarkPaths":
        """Resolve relative roots beside the YAML file; environment values override YAML."""
        import yaml

        config_path = Path(config_path).resolve()
        settings = yaml.safe_load(config_path.read_text())["paths"]

        def resolve(key: str, env: str) -> Path:
            value = os.environ.get(env) or settings[key]
            path = Path(value).expanduser()
            return (config_path.parent / path).resolve() if not path.is_absolute() else path

        return cls(
            project_root=resolve("project_root", "PROJECT_ROOT"),
            data_root=resolve("datasets_root", "DATA_ROOT"),
            runs_root=resolve("runs_root", "OUTPUT_ROOT"),
            cache_root=resolve("cache_root", "CACHE_ROOT"),
        )

    # --- EgoDex helpers ---
    @property
    def egodex_root(self) -> Path:
        return (
            Path(os.environ.get("EGODEX_ROOT") or self.data_root / "egodex").expanduser().resolve()
        )

    @property
    def egodex_raw(self) -> Path:
        return self.egodex_root / "raw"

    @property
    def egodex_processed(self) -> Path:
        return self.egodex_root / "processed"

    # --- Canonical runs structure (model-first layout) ---
    @property
    def index_root(self) -> Path:
        """Shared indices root: <output_root>/index/"""
        return self.runs_root / "index"

    def index_dir(self, dataset_name: str) -> Path:
        """Get index directory for a dataset (e.g., 'egodex_1', 'egodex_1_2')."""
        return self.index_root / dataset_name

    @property
    def policies_root(self) -> Path:
        """Policies root: <output_root>/policies/"""
        return self.runs_root / "policies"

    def policy_dir(self, policy_type: str, split_name: str, mode: str = "training") -> Path:
        """
        Get policy training/testing directory.

        Args:
            policy_type: 'act', 'diffusion', etc.
            split_name: 'train_egodex_1', 'train_egodex_1_2', etc.
            mode: 'training' or 'testing'

        Returns:
            Path like <output_root>/policies/act/training/train_egodex_1/
        """
        return self.policies_root / policy_type / mode / split_name

    @property
    def world_model_root(self) -> Path:
        """World models root: <output_root>/world_model/"""
        return self.runs_root / "world_model"

    def world_model_dir(self, model_type: str, split_name: str, mode: str = "training") -> Path:
        """
        Get world model training/testing directory.

        Args:
            model_type: 'lewm', 'dexwm', 'vjepa2_ac', 'vjepa2_no_ac', 'pointworld', etc.
            split_name: 'train_egodex_1', 'train_egodex_1_2', etc.
            mode: 'training' or 'testing'

        Returns:
            Path like <output_root>/world_model/lewm/training/train_egodex_1/
        """
        return self.world_model_root / model_type / mode / split_name

    def extraction_dir(self, model_type: str, dataset_name: str) -> Path:
        """
        Get the extraction cache directory for a world model.

        Args:
            model_type: 'dexwm', 'vjepa2_ac', etc.
            dataset_name: 'egodex_1', 'egodex_1_2', etc.

        Returns:
            Path like <output_root>/world_model/dexwm/extraction/
        """
        return self.world_model_root / model_type / "extraction" / dataset_name

    # --- run helpers (legacy, kept for compatibility) ---
    def run_dir(self, name: str) -> Path:
        safe = name.strip().replace(" ", "_")
        return self.runs_root / safe

    def ensure_all(self) -> None:
        for p in [
            self.data_root,
            self.runs_root,
            self.cache_root,
            self.egodex_raw,
            self.egodex_processed,
            self.index_root,
            self.policies_root,
            self.world_model_root,
        ]:
            p.mkdir(parents=True, exist_ok=True)
