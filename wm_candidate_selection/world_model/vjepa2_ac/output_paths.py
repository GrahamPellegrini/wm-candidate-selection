from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from wm_candidate_selection.world_model.vjepa2_ac.common import slugify


def _stable_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _file_fp(path: Path) -> dict[str, Any]:
    st = Path(path).stat()
    return {
        "path": str(path),
        "mtime": float(st.st_mtime),
        "size": int(st.st_size),
    }


def resolve_world_model_output_dir(
    *,
    world_model_root: Path,
    split_name: str,
    model_id: str,
    model_loader: str,
    model_hub_repo: str | None,
    model_hub_entrypoint: str | None,
    model_hub_ref: str | None,
    semantic_manifest: dict[str, Any] | None,
    windows_pkl: Path,
    pose_manifest: dict[str, Any] | None,
    max_windows: int | None,
    k_frames: int,
    frame_sampling: str,
    batch_size: int,
    run_name: str | None,
) -> tuple[Path, str, str]:
    split_slug = slugify(split_name)
    model_slug = slugify(model_id.split("/")[-1])
    pipeline_id = slugify(run_name) if run_name else f"vjepa2_ac_{model_slug}"

    payload = {
        "split_name": str(split_name),
        "pipeline_id": pipeline_id,
        "model_id": str(model_id),
        "model_loader": str(model_loader),
        "model_hub_repo": model_hub_repo,
        "model_hub_entrypoint": model_hub_entrypoint,
        "model_hub_ref": model_hub_ref,
        "semantic_build_id": (semantic_manifest or {}).get("build_id"),
        "semantic_model_id": (semantic_manifest or {}).get("model_id"),
        "semantic_manifest_mtime": (semantic_manifest or {}).get("_source_mtime"),
        "windows_pkl": _file_fp(Path(windows_pkl)),
        "pose_build_id": (pose_manifest or {}).get("build_id"),
        "pose_pipeline_id": (pose_manifest or {}).get("pipeline_id"),
        "max_windows": max_windows,
        "k_frames": int(k_frames),
        "frame_sampling": str(frame_sampling),
        "batch_size": int(batch_size),
    }
    build_id = hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()[:16]

    out_dir = Path(world_model_root) / split_slug / pipeline_id / build_id
    return out_dir, pipeline_id, build_id
