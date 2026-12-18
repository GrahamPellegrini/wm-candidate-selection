from __future__ import annotations

from pathlib import Path
from typing import Any

from wm_candidate_selection.utils.paths import BenchmarkPaths
from wm_candidate_selection.world_model.vjepa2_ac.extraction import (
    ExtractionArtifacts,
    infer_obs_pred_from_windows_path,
    prepare_extraction_session,
    run_extraction_batches,
    shard_bounds,
)
from wm_candidate_selection.world_model.vjepa2_ac.io import (
    build_lean_rows_from_windows,
    load_manifest,
    load_pose_masks,
    load_semantic_rows,
    load_windows_map,
    resolve_pose_dir,
    resolve_semantic_dir,
)
from wm_candidate_selection.world_model.vjepa2_ac.manifest import write_manifest
from wm_candidate_selection.world_model.vjepa2_ac.model_loader import Vjepa2Encoder
from wm_candidate_selection.world_model.vjepa2_ac.output_paths import resolve_world_model_output_dir
from wm_candidate_selection.world_model.vjepa2_ac.registry import (
    assert_allowed_use,
    get_default_model_id,
    get_registry_entry,
    load_model_registry,
)


def build_vjepa2_ac_index(
    *,
    split_name: str,
    windows_pkl: Path | None,
    semantic_dir: Path | None,
    pose_dir: Path | None,
    world_model_root: Path,
    model_id: str | None,
    conditioning_mode: str,
    max_windows: int | None,
    full: bool,
    batch_size: int,
    k_frames: int,
    frame_sampling: str,
    force: bool,
    run_name: str | None,
    device: str,
    allow_stub: bool,
    required_use: str,
    embedding_dim: int,
    num_shards: int,
    shard_idx: int,
) -> Path:
    paths = BenchmarkPaths.from_env()
    conditioning_mode = str(conditioning_mode).strip().lower()
    if conditioning_mode not in {"semantic", "lean"}:
        raise ValueError(
            f"Unsupported conditioning_mode '{conditioning_mode}'; expected semantic or lean"
        )

    semantic_index_dir: Path | None = None
    semantic_manifest: dict[str, Any] | None = None
    if conditioning_mode == "semantic":
        semantic_index_dir = resolve_semantic_dir(split_name=split_name, semantic_dir=semantic_dir)
        semantic_manifest = load_manifest(semantic_index_dir / "manifest.json")
        semantic_manifest["_source_mtime"] = (semantic_index_dir / "manifest.json").stat().st_mtime

    windows_pkl_path = Path(windows_pkl) if windows_pkl is not None else None
    if windows_pkl_path is None:
        raw = str((semantic_manifest or {}).get("windows_pkl", {}).get("path", "")).strip()
        if not raw:
            raise ValueError(
                "windows_pkl was not provided and no semantic manifest windows path is available"
            )
        windows_pkl_path = Path(raw)
    if not windows_pkl_path.exists():
        raise FileNotFoundError(f"Windows index not found: {windows_pkl_path}")

    if conditioning_mode == "semantic":
        semantic_rows = load_semantic_rows(semantic_index_dir)
        if not semantic_rows:
            raise RuntimeError("No semantic rows available for V-JEPA2 extraction")
    else:
        semantic_rows = build_lean_rows_from_windows(windows_pkl_path)
        if not semantic_rows:
            raise RuntimeError("No windows available to build lean V-JEPA2 + action head rows")

    if not full and max_windows is not None:
        semantic_rows = semantic_rows[: int(max_windows)]
    elif not full and max_windows is None:
        semantic_rows = semantic_rows[:2000]
    rows_total_before_shard = int(len(semantic_rows))
    shard_start, shard_end = shard_bounds(rows_total_before_shard, int(num_shards), int(shard_idx))
    semantic_rows = semantic_rows[shard_start:shard_end]
    if len(semantic_rows) == 0:
        raise RuntimeError(
            f"No rows assigned to shard {int(shard_idx)}/{int(num_shards)} "
            f"(selected_rows={rows_total_before_shard}, range={shard_start}:{shard_end})"
        )

    windows_map = load_windows_map(windows_pkl_path)
    if conditioning_mode == "lean":
        pose_index_dir = None
        pose_manifest = None
        pose_masks = {}
    else:
        pose_index_dir = resolve_pose_dir(split_name=split_name, pose_dir=pose_dir)
        pose_manifest = (
            load_manifest(pose_index_dir / "manifest.json") if pose_index_dir is not None else None
        )
        pose_masks = load_pose_masks(pose_index_dir)

    registry_path = paths.project_root / "config" / "models.yaml"
    registry = load_model_registry(registry_path)
    selected_model_id = model_id if model_id is not None else get_default_model_id(registry)
    entry = get_registry_entry(registry, selected_model_id)
    assert_allowed_use(entry, required_use=required_use)

    out_dir_root, pipeline_id, build_id = resolve_world_model_output_dir(
        world_model_root=Path(world_model_root),
        split_name=split_name,
        model_id=entry.id,
        model_loader=entry.loader,
        model_hub_repo=entry.hub_repo,
        model_hub_entrypoint=entry.hub_entrypoint,
        model_hub_ref=entry.hub_ref,
        semantic_manifest=semantic_manifest,
        windows_pkl=windows_pkl_path,
        pose_manifest=pose_manifest,
        max_windows=None if full else max_windows,
        k_frames=int(k_frames),
        frame_sampling=str(frame_sampling),
        batch_size=int(batch_size),
        run_name=run_name,
    )
    out_dir = out_dir_root / f"shard_{int(shard_idx)}" if int(num_shards) > 1 else out_dir_root
    out_dir.mkdir(parents=True, exist_ok=True)

    print("======================================")
    print("V-JEPA2 Feature Extraction")
    print("======================================")
    print(f"Split:            {split_name}")
    print(f"Conditioning mode:{conditioning_mode}")
    print(f"Semantic index:   {semantic_index_dir if semantic_index_dir is not None else 'none'}")
    print(f"Pose index:       {pose_index_dir if pose_index_dir is not None else 'none'}")
    print(f"Rows selected:    {len(semantic_rows)}")
    if int(num_shards) > 1:
        print(
            f"Shard:            {int(shard_idx)}/{int(num_shards)} "
            f"[{shard_start}:{shard_end}] of {rows_total_before_shard}"
        )
    print(f"Windows index:    {windows_pkl_path}")
    print(f"Model:            {entry.id}")
    print(f"Pipeline id:      {pipeline_id}")
    print(f"Build id:         {build_id}")
    print(f"Output:           {out_dir}")
    print("======================================")

    ids_path = out_dir / "window_ids.txt"
    meta_path = out_dir / "meta.jsonl"
    cond_path = out_dir / "conditioning.jsonl"
    emb_path = out_dir / "embeddings.npy"
    progress_path = out_dir / "progress.json"

    encoder = Vjepa2Encoder(
        entry=entry,
        device=device,
        allow_stub=bool(allow_stub),
        embed_dim=int(embedding_dim),
    )
    runtime = encoder.runtime_info
    embed_dim = int(runtime.embed_dim)

    obs_len, pred_len = infer_obs_pred_from_windows_path(windows_pkl_path)
    num_total = len(semantic_rows)

    artifacts = ExtractionArtifacts(
        ids_path=ids_path,
        meta_path=meta_path,
        cond_path=cond_path,
        emb_path=emb_path,
        progress_path=progress_path,
    )
    session = prepare_extraction_session(
        artifacts=artifacts,
        force=bool(force),
        num_total=int(num_total),
        embed_dim=int(embed_dim),
        split_name=str(split_name),
        pipeline_id=str(pipeline_id),
        build_id=str(build_id),
        model_id=str(entry.id),
        batch_size=int(batch_size),
        num_shards=int(num_shards),
        shard_idx=int(shard_idx),
    )
    import time as _time

    _extraction_start = _time.perf_counter()
    num_processed = run_extraction_batches(
        semantic_rows=semantic_rows,
        windows_map=windows_map,
        pose_masks=pose_masks,
        windows_pkl_path=windows_pkl_path,
        conditioning_mode=conditioning_mode,
        encoder=encoder,
        batch_size=int(batch_size),
        obs_len=int(obs_len),
        pred_len=int(pred_len),
        k_frames=int(k_frames),
        frame_sampling=str(frame_sampling),
        artifacts=artifacts,
        session=session,
    )
    _extraction_elapsed = _time.perf_counter() - _extraction_start
    _extraction_wps = float(num_processed) / max(_extraction_elapsed, 1e-6)

    if num_processed != num_total:
        raise RuntimeError(f"V-JEPA2 extraction incomplete: {num_processed}/{num_total}")

    manifest_path = write_manifest(
        out_dir=out_dir,
        repo_root=paths.project_root,
        split_name=split_name,
        pipeline_id=pipeline_id,
        build_id=build_id,
        model_entry=entry,
        semantic_index_dir=semantic_index_dir,
        semantic_manifest=semantic_manifest,
        pose_index_dir=pose_index_dir,
        pose_manifest=pose_manifest,
        windows_pkl=windows_pkl_path,
        max_windows=None if full else max_windows,
        obs_len=int(obs_len),
        pred_len=int(pred_len),
        k_frames=int(k_frames),
        frame_sampling=str(frame_sampling),
        batch_size=int(batch_size),
        embedding_dim=int(embed_dim),
        total_windows=int(num_total),
        torch_home=runtime.torch_home,
        extraction_elapsed_seconds=round(_extraction_elapsed, 3),
        extraction_windows_per_sec=round(_extraction_wps, 3),
    )

    print("")
    print("✓ V-JEPA2 extraction complete")
    print(f"  Output directory: {out_dir}")
    print(f"  Manifest: {manifest_path}")
    print(f"  Runtime loader: {runtime.loader} (stub={runtime.stub_mode})")
    return out_dir
