from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from numpy.lib.format import open_memmap

from wm_candidate_selection.data.video import extract_frames_opencv, get_frame_indices
from wm_candidate_selection.utils.paths import BenchmarkPaths
from wm_candidate_selection.world_model.vjepa2_ac.io import SemanticRow
from wm_candidate_selection.world_model.vjepa2_ac.model_loader import Vjepa2Encoder


def count_lines(path: Path) -> int:
    if not Path(path).exists():
        return 0
    with Path(path).open("r", encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def truncate_to_n_lines(path: Path, keep_lines: int) -> None:
    path = Path(path)
    if keep_lines <= 0:
        path.write_text("", encoding="utf-8")
        return
    kept: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if idx >= keep_lines:
                break
            kept.append(line)
    with path.open("w", encoding="utf-8") as handle:
        handle.writelines(kept)


def infer_obs_pred_from_windows_path(path: Path) -> tuple[int, int]:
    name = Path(path).name
    m_obs = re.search(r"obs(\d+)", name)
    m_pred = re.search(r"pred(\d+)", name)
    obs = int(m_obs.group(1)) if m_obs else 16
    pred = int(m_pred.group(1)) if m_pred else 16
    return obs, pred


def conditioning_text(
    caption: str, tags: dict[str, Any], mask_summary: dict[str, Any] | None
) -> str:
    base = {"caption": str(caption), "tags": tags}
    if mask_summary is not None:
        base["mask_summary"] = mask_summary
    return json.dumps(base, sort_keys=True, ensure_ascii=False)


def format_progress_bar(done: int, total: int, width: int = 24) -> str:
    if int(total) <= 0:
        return "." * int(width)
    filled = max(0, min(int(width), int(int(done) * int(width) / int(total))))
    return ("#" * int(filled)) + ("-" * int(int(width) - int(filled)))


def shard_bounds(total_rows: int, num_shards: int, shard_idx: int) -> tuple[int, int]:
    if int(num_shards) <= 1:
        return 0, int(total_rows)
    base = int(total_rows) // int(num_shards)
    remainder = int(total_rows) % int(num_shards)
    start = int(shard_idx) * base + min(int(shard_idx), remainder)
    end = start + base + (1 if int(shard_idx) < remainder else 0)
    return int(start), int(end)


@dataclass(frozen=True)
class ExtractionArtifacts:
    ids_path: Path
    meta_path: Path
    cond_path: Path
    emb_path: Path
    progress_path: Path


@dataclass
class ExtractionSession:
    embeddings_mm: Any
    num_processed: int
    write_progress: Callable[[str, int], None]


def prepare_extraction_session(
    *,
    artifacts: ExtractionArtifacts,
    force: bool,
    num_total: int,
    embed_dim: int,
    split_name: str,
    pipeline_id: str,
    build_id: str,
    model_id: str,
    batch_size: int,
    num_shards: int,
    shard_idx: int,
) -> ExtractionSession:
    ids_path = artifacts.ids_path
    meta_path = artifacts.meta_path
    cond_path = artifacts.cond_path
    emb_path = artifacts.emb_path
    progress_path = artifacts.progress_path

    num_processed = 0
    embeddings_mm: Any = None

    def _write_progress(status: str, processed: int) -> None:
        payload = {
            "schema_version": "wm_candidate_selection.vjepa2_ac_progress.v1",
            "status": str(status),
            "split_name": str(split_name),
            "pipeline_id": str(pipeline_id),
            "build_id": str(build_id),
            "model_id": str(model_id),
            "total_windows": int(num_total),
            "num_processed": int(processed),
            "embedding_dim": int(embed_dim),
            "batch_size": int(batch_size),
            "num_shards": int(num_shards),
            "shard_idx": int(shard_idx),
        }
        progress_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if force:
        for path in (ids_path, meta_path, cond_path, emb_path, progress_path):
            if path.exists():
                path.unlink()

    resume_ready = (
        (not force)
        and progress_path.exists()
        and emb_path.exists()
        and ids_path.exists()
        and meta_path.exists()
        and cond_path.exists()
    )
    if resume_ready:
        try:
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            saved_total = int(progress.get("total_windows", -1))
            saved_done = int(progress.get("num_processed", 0))
            saved_build = str(progress.get("build_id", ""))
            saved_model = str(progress.get("model_id", ""))
            saved_dim = int(progress.get("embedding_dim", -1))
        except Exception:
            resume_ready = False
        else:
            if (
                saved_total != num_total
                or saved_build != build_id
                or saved_model != model_id
                or saved_dim != embed_dim
            ):
                resume_ready = False

    if resume_ready:
        ids_rows = count_lines(ids_path)
        meta_rows = count_lines(meta_path)
        cond_rows = count_lines(cond_path)
        durable = min(num_total, saved_done, ids_rows, meta_rows, cond_rows)
        high = max(ids_rows, meta_rows, cond_rows)
        if durable < high:
            truncate_to_n_lines(ids_path, durable)
            truncate_to_n_lines(meta_path, durable)
            truncate_to_n_lines(cond_path, durable)
        try:
            embeddings_mm = np.load(emb_path, mmap_mode="r+")
        except Exception:
            resume_ready = False
        else:
            if tuple(embeddings_mm.shape) != (num_total, embed_dim):
                resume_ready = False

        if resume_ready:
            num_processed = int(durable)
            _write_progress("running", num_processed)
            print(f"↻ Resume checkpoint found: continuing from {num_processed}/{num_total} windows")

    if not resume_ready:
        embeddings_mm = open_memmap(
            emb_path, mode="w+", dtype=np.float32, shape=(num_total, embed_dim)
        )
        ids_path.write_text("", encoding="utf-8")
        meta_path.write_text("", encoding="utf-8")
        cond_path.write_text("", encoding="utf-8")
        num_processed = 0
        _write_progress("running", num_processed)

    return ExtractionSession(
        embeddings_mm=embeddings_mm, num_processed=num_processed, write_progress=_write_progress
    )


def run_extraction_batches(
    *,
    semantic_rows: Sequence[SemanticRow],
    windows_map: Mapping[str, Any],
    pose_masks: Mapping[str, Any],
    windows_pkl_path: Path,
    conditioning_mode: str,
    encoder: Vjepa2Encoder,
    batch_size: int,
    obs_len: int,
    pred_len: int,
    k_frames: int,
    frame_sampling: str,
    artifacts: ExtractionArtifacts,
    session: ExtractionSession,
) -> int:
    num_total = int(len(semantic_rows))
    start_ts = time.time()
    resume_start = int(session.num_processed)

    with (
        artifacts.ids_path.open("a", encoding="utf-8") as f_ids,
        artifacts.meta_path.open("a", encoding="utf-8") as f_meta,
        artifacts.cond_path.open("a", encoding="utf-8") as f_cond,
    ):
        batch_idx = 0
        for batch_start in range(session.num_processed, num_total, int(batch_size)):
            batch_idx += 1
            batch_rows = semantic_rows[batch_start : batch_start + int(batch_size)]
            frames_batch: list[np.ndarray] = []
            cond_texts: list[str] = []
            meta_payloads: list[dict[str, Any]] = []
            cond_payloads: list[dict[str, Any]] = []
            window_ids: list[str] = []

            for row in batch_rows:
                window = windows_map.get(row.window_id)

                # Use window from map if available, otherwise reconstruct from semantic row
                if window is None:
                    # Reconstruct mp4_path from task/episode structure
                    mp4_path = (
                        BenchmarkPaths.from_env().egodex_raw
                        / "train_full"
                        / row.task
                        / f"episodes_{row.episode_id}"
                        / "video.mp4"
                    )
                    t0 = int(row.t0)
                else:
                    mp4_path = window.mp4_path
                    t0 = int(window.t0)

                frame_indices = get_frame_indices(
                    t0=t0,
                    obs_len=int(obs_len),
                    pred_len=int(pred_len),
                    k_frames=int(k_frames),
                    sampling=str(frame_sampling),
                )
                frames = extract_frames_opencv(
                    mp4_path=mp4_path,
                    frame_indices=frame_indices,
                    target_shape=(224, 224),
                )
                if frames is None or len(frames) == 0:
                    raise RuntimeError(f"No frames extracted for window '{row.window_id}'")

                mask_summary_obj = pose_masks.get(row.window_id)
                mask_summary = None
                if mask_summary_obj is not None:
                    mask_summary = {
                        "num_frames": int(mask_summary_obj.num_frames),
                        "num_boxes": int(mask_summary_obj.num_boxes),
                        "num_masks": int(mask_summary_obj.num_masks),
                    }

                cond_payload = {
                    "window_id": row.window_id,
                    "caption": row.caption,
                    "tags": row.tags,
                    "mask_summary": mask_summary,
                    "conditioning_mode": conditioning_mode,
                }
                meta_payload = {
                    "window_id": row.window_id,
                    "task": row.task,
                    "episode_id": row.episode_id,
                    "t0": int(row.t0),
                }

                frames_batch.append(frames)
                cond_texts.append(conditioning_text(row.caption, row.tags, mask_summary))
                meta_payloads.append(meta_payload)
                cond_payloads.append(cond_payload)
                window_ids.append(row.window_id)

            emb_np = encoder.encode_batch(frames_batch=frames_batch, conditioning_texts=cond_texts)
            batch_end = batch_start + len(batch_rows)
            session.embeddings_mm[batch_start:batch_end] = emb_np

            for idx in range(len(batch_rows)):
                f_ids.write(window_ids[idx] + "\n")
                f_meta.write(json.dumps(meta_payloads[idx], ensure_ascii=False) + "\n")
                f_cond.write(json.dumps(cond_payloads[idx], ensure_ascii=False) + "\n")

            session.num_processed = int(batch_end)
            session.write_progress("running", session.num_processed)

            if (batch_idx % 4) == 0 or session.num_processed == num_total:
                session.embeddings_mm.flush()

            elapsed = max(1e-6, time.time() - start_ts)
            wps = float(max(0, session.num_processed - resume_start)) / elapsed
            pct = 100.0 * float(session.num_processed) / float(num_total) if num_total > 0 else 0.0
            eta_sec = (
                (float(max(0, num_total - session.num_processed)) / wps) if wps > 1e-9 else -1.0
            )
            eta_txt = f"{eta_sec / 60.0:.1f}m" if eta_sec >= 0.0 else "n/a"
            bar = format_progress_bar(session.num_processed, num_total, width=24)
            print(
                f"  Batch {batch_idx}: [{bar}] {session.num_processed}/{num_total} ({pct:.1f}%) | "
                f"batch={len(batch_rows)} | elapsed={elapsed:.1f}s | "
                f"windows/sec={wps:.2f} | eta={eta_txt}",
                flush=True,
            )

    session.embeddings_mm.flush()
    del session.embeddings_mm
    session.write_progress("completed", session.num_processed)
    return int(session.num_processed)
