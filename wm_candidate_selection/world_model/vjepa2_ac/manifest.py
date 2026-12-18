from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from wm_candidate_selection.world_model.vjepa2_ac.registry import ModelRegistryEntry


@dataclass(frozen=True)
class Vjepa2Manifest:
    schema_version: str
    timestamp_utc: str
    git_commit: str | None
    split_name: str
    pipeline_id: str
    build_id: str
    model_id: str
    model_provider: str
    model_source_url: str
    model_license: str
    model_license_url: str
    model_allowed_use: list[str]
    model_loader: str
    model_hub_repo: str | None
    model_hub_entrypoint: str | None
    model_hub_ref: str | None
    semantic_index_dir: str | None
    semantic_build_id: str | None
    semantic_model_id: str | None
    pose_index_dir: str | None
    pose_build_id: str | None
    windows_pkl: dict[str, Any]
    max_windows: int | None
    k_frames: int
    frame_sampling: str
    batch_size: int
    embedding_dim: int
    total_windows: int
    torch_home: str | None
    extraction_elapsed_seconds: float | None = None
    extraction_windows_per_sec: float | None = None
    obs_len: int | None = None
    pred_len: int | None = None
    max_frame_offset: int | None = None
    observation_frame_offsets: list[int] | None = None
    frames_include_prediction_horizon: bool | None = None


def _git_commit(repo_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def _file_fingerprint(path: Path) -> dict[str, Any]:
    st = Path(path).stat()
    return {
        "path": str(path),
        "mtime": float(st.st_mtime),
        "size": int(st.st_size),
    }


def write_manifest(
    *,
    out_dir: Path,
    repo_root: Path,
    split_name: str,
    pipeline_id: str,
    build_id: str,
    model_entry: ModelRegistryEntry,
    semantic_index_dir: Path | None,
    semantic_manifest: dict[str, Any] | None,
    pose_index_dir: Path | None,
    pose_manifest: dict[str, Any] | None,
    windows_pkl: Path,
    max_windows: int | None,
    k_frames: int,
    frame_sampling: str,
    batch_size: int,
    embedding_dim: int,
    total_windows: int,
    torch_home: str | None,
    obs_len: int | None = None,
    pred_len: int | None = None,
    extraction_elapsed_seconds: float | None = None,
    extraction_windows_per_sec: float | None = None,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Record frame causality as measured evidence, not as an assertion. Downstream guard
    # manifests carry these forward so the fair-evaluation contract can check causality
    # against what was actually encoded rather than against a constant.
    max_frame_offset: int | None = None
    includes_horizon: bool | None = None
    observation_frame_offsets: list[int] | None = None
    if obs_len is not None and pred_len is not None:
        from wm_candidate_selection.data.video import get_frame_indices

        probe = get_frame_indices(
            t0=0,
            obs_len=int(obs_len),
            pred_len=int(pred_len),
            k_frames=int(k_frames),
            sampling=str(frame_sampling),
        )
        max_frame_offset = int(max(probe)) if probe else None
        observation_frame_offsets = [int(offset) for offset in probe]
        includes_horizon = (
            None if max_frame_offset is None else bool(max_frame_offset > int(obs_len) - 1)
        )

    manifest = Vjepa2Manifest(
        schema_version="wm_candidate_selection.vjepa2_ac_manifest.v1",
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        git_commit=_git_commit(repo_root),
        split_name=str(split_name),
        pipeline_id=str(pipeline_id),
        build_id=str(build_id),
        model_id=model_entry.id,
        model_provider=model_entry.provider,
        model_source_url=model_entry.source_url,
        model_license=model_entry.license,
        model_license_url=model_entry.license_url,
        model_allowed_use=list(model_entry.allowed_use),
        model_loader=model_entry.loader,
        model_hub_repo=model_entry.hub_repo,
        model_hub_entrypoint=model_entry.hub_entrypoint,
        model_hub_ref=model_entry.hub_ref,
        semantic_index_dir=str(semantic_index_dir) if semantic_index_dir is not None else None,
        semantic_build_id=(semantic_manifest or {}).get("build_id"),
        semantic_model_id=(semantic_manifest or {}).get("model_id"),
        pose_index_dir=str(pose_index_dir) if pose_index_dir is not None else None,
        pose_build_id=(pose_manifest or {}).get("build_id"),
        windows_pkl=_file_fingerprint(Path(windows_pkl)),
        max_windows=max_windows if max_windows is None else int(max_windows),
        k_frames=int(k_frames),
        frame_sampling=str(frame_sampling),
        obs_len=None if obs_len is None else int(obs_len),
        pred_len=None if pred_len is None else int(pred_len),
        max_frame_offset=max_frame_offset,
        observation_frame_offsets=observation_frame_offsets,
        frames_include_prediction_horizon=includes_horizon,
        batch_size=int(batch_size),
        embedding_dim=int(embedding_dim),
        total_windows=int(total_windows),
        torch_home=str(torch_home) if torch_home is not None else None,
        extraction_elapsed_seconds=float(extraction_elapsed_seconds)
        if extraction_elapsed_seconds is not None
        else None,
        extraction_windows_per_sec=float(extraction_windows_per_sec)
        if extraction_windows_per_sec is not None
        else None,
    )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(asdict(manifest), indent=2), encoding="utf-8")
    return manifest_path
