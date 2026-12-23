"""DexWM feature extraction pipeline.

Extracts DINOv2 patch embeddings from observation windows and stores
mean-pooled latents per window - the same format consumed by
DexWMScorer.  Mirrors the vjepa2_ac/extraction.py interface so it can be
driven by the same CLI pattern.

Output layout (parallel to vjepa2_ac):
  <output_dir>/
    emb.npy          float32 memmap (N_windows, D_encoder)
    ids.jsonl        {"row": int, "episode_id": str, "window_id": str, ...}
    progress.jsonl   one line per completed window (for resume support)
    manifest.json    run metadata
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.format import open_memmap

from wm_candidate_selection.data.video import extract_frames_opencv
from wm_candidate_selection.world_model.dexwm.model import DexWMWrapper, load_dexwm
from wm_candidate_selection.world_model.evaluation_contract import file_sha256 as _file_sha256
from wm_candidate_selection.world_model.training import git_dirty, git_rev


@dataclass(frozen=True)
class DexWMExtractionConfig:
    windows_pkl: str
    output_dir: str
    split: str = "train_part1"
    image_size: int = 224
    batch_size: int = 32
    device: str = "cuda"
    weights_path: str | None = None
    action_dim: int = 7
    pred_len: int = 16
    obs_len: int = 1
    num_workers: int = 4
    force: bool = False
    shard_idx: int = 0
    num_shards: int = 1
    limit_windows: int | None = None


def run_dexwm_extraction(config: DexWMExtractionConfig) -> Path:
    """Extract DINOv2 embeddings for all windows; return output_dir."""
    import pickle

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    emb_path = output_dir / "emb.npy"
    ids_path = output_dir / "ids.jsonl"
    progress_path = output_dir / "progress.jsonl"
    manifest_path = output_dir / "manifest.json"

    # Read trusted windows with compatibility for legacy module prefixes.
    class CustomUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith("wact."):

                class StubWindow:
                    pass

                return StubWindow
            return super().find_class(module, name)

    with open(config.windows_pkl, "rb") as fh:
        unpickler = CustomUnpickler(fh)
        windows_all: list[Any] = unpickler.load()

    windows = [w for w in windows_all if _window_matches_split(w, config.split)]
    if not windows:
        raise ValueError(f"No windows found for split={config.split!r} in {config.windows_pkl}")
    if config.limit_windows is not None:
        windows = windows[: max(0, int(config.limit_windows))]
        if not windows:
            raise ValueError("limit_windows selected zero windows")

    # Shard
    total = len(windows)
    if config.num_shards > 1:
        base = total // config.num_shards
        remainder = total % config.num_shards
        start = config.shard_idx * base + min(config.shard_idx, remainder)
        end = start + base + (1 if config.shard_idx < remainder else 0)
        windows = windows[start:end]

    N = len(windows)

    # Load model
    if config.weights_path is None:
        print(
            "[dexwm extract] WARNING: No weights_path provided. "
            "DexWM will attempt to initialize, but encoding may fail or use fallback. "
            "For full functionality, provide --weights-path /path/to/checkpoint.pt"
        )

    try:
        model = load_dexwm(
            weights_path=config.weights_path,
            device=config.device,
            action_dim=config.action_dim,
            pred_len=config.pred_len,
            image_size=config.image_size,
            encode_only=True,
        )
    except RuntimeError as exc:
        print(
            f"[dexwm extract] ERROR: Failed to load DexWM model: {exc}\n"
            f"Cannot proceed with extraction."
        )
        raise

    D = _infer_embedding_dim(model, image_size=config.image_size)
    reset_partial = bool(config.force)
    if emb_path.exists() and not config.force:
        try:
            existing = np.load(str(emb_path), mmap_mode="r")
            if tuple(existing.shape) != (N, D):
                print(
                    "[dexwm extract] existing emb.npy shape mismatch; restarting extraction "
                    f"(found {tuple(existing.shape)}, expected {(N, D)})"
                )
                reset_partial = True
        except Exception as exc:
            print(
                f"[dexwm extract] could not inspect existing emb.npy ({exc}); restarting extraction"
            )
            reset_partial = True

    # Resume only when the existing embedding file is compatible.
    done_ids: set[str] = set()
    if progress_path.exists() and not reset_partial:
        with progress_path.open() as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                    done_ids.add(str(row.get("window_id", "")))
                except json.JSONDecodeError:
                    pass

    if emb_path.exists() and not reset_partial:
        emb = open_memmap(str(emb_path), mode="r+", dtype="float32", shape=(N, D))
        ids_mode = "a"
        progress_mode = "a"
    else:
        emb = open_memmap(str(emb_path), mode="w+", dtype="float32", shape=(N, D))
        ids_mode = "w"
        progress_mode = "w"

    started_at = time.perf_counter()
    n_done = len(done_ids)
    ids_written: set[str] = set(done_ids)
    # Frame offsets from t0 actually encoded, collected during extraction.
    observed_frame_offsets: set[int] = set()

    ids_fh = ids_path.open(ids_mode, encoding="utf-8")
    prog_fh = progress_path.open(progress_mode, encoding="utf-8")

    try:
        batch_indices: list[int] = []
        batch_windows: list[Any] = []

        def flush_batch() -> None:
            nonlocal n_done
            if not batch_windows:
                return
            frames_list = []
            for w in batch_windows:
                frames = _load_last_obs_frame(
                    w, image_size=config.image_size, offsets_seen=observed_frame_offsets
                )
                frames_list.append(frames)

            import torch

            imgs = np.stack(frames_list, axis=0).astype(np.float32) / 255.0
            imgs = np.transpose(imgs, (0, 3, 1, 2))
            imgs_t = torch.as_tensor(imgs, dtype=torch.float32).to(model._device)
            # encode returns (B, N_patches, D)
            patch_embs = model.encode(imgs_t)
            mean_embs = patch_embs.mean(dim=1).cpu().numpy().astype(np.float32)
            if int(mean_embs.shape[-1]) != D:
                raise ValueError(
                    f"DexWM embedding dim changed during extraction: {mean_embs.shape[-1]} != {D}"
                )

            for local_i, (row_i, w) in enumerate(zip(batch_indices, batch_windows)):
                wid = _window_id(w, row_i)
                emb[row_i] = mean_embs[local_i]
                if wid not in ids_written:
                    ids_fh.write(
                        json.dumps(
                            {
                                "row": row_i,
                                "window_id": wid,
                                "episode_id": _window_field(w, "episode_id", ""),
                                "split": config.split,
                            }
                        )
                        + "\n"
                    )
                    ids_written.add(wid)
                prog_fh.write(json.dumps({"row": row_i, "window_id": wid}) + "\n")
                n_done += 1

            batch_indices.clear()
            batch_windows.clear()

        for row_i, w in enumerate(windows):
            wid = _window_id(w, row_i)
            if wid in done_ids:
                continue
            batch_indices.append(row_i)
            batch_windows.append(w)
            if len(batch_windows) >= config.batch_size:
                flush_batch()
                elapsed = time.perf_counter() - started_at
                wps = n_done / max(elapsed, 1e-6)
                print(f"  [dexwm extract] {n_done}/{N}  {wps:.1f} win/s")

        flush_batch()

    finally:
        ids_fh.close()
        prog_fh.close()
        emb.flush()

    elapsed_total = time.perf_counter() - started_at
    manifest: dict[str, Any] = {
        "schema_version": "wm_candidate_selection.dexwm_extraction_manifest.v1",
        "split": config.split,
        "n_windows": N,
        "emb_shape": [N, D],
        "elapsed_seconds": float(elapsed_total),
        "windows_per_sec": float(N / max(elapsed_total, 1e-6)),
        "output_dir": str(output_dir),
        "image_size": config.image_size,
        # Which frame of the window is actually encoded, as an offset from t0, observed
        # during extraction rather than assumed. DexWM encodes the LAST observation frame
        # (t0 + window.obs_len - 1), which is aligned with current_state; V-JEPA2 encodes
        # t0. Recording it makes the cross-model observation offset visible in provenance
        # instead of only in the code.
        "observation_frame_offsets": sorted(observed_frame_offsets),
        "max_frame_offset": (max(observed_frame_offsets) if observed_frame_offsets else None),
        "frames_include_prediction_horizon": False,
        "frame_selection": "last_obs",
        "dino_dim": D,
        "embedding_dim": D,
        "windows_pkl": str(config.windows_pkl),
        "windows_pkl_sha256": _file_sha256(Path(config.windows_pkl)),
        "ids_jsonl_sha256": _file_sha256(ids_path),
        "weights_path": config.weights_path,
        "weights_sha256": (
            None if config.weights_path is None else _file_sha256(Path(config.weights_path))
        ),
        "shard_index": int(config.shard_idx),
        "num_shards": int(config.num_shards),
        "limit_windows": config.limit_windows,
        "decode_fail_closed": True,
        "zero_frame_fallback": False,
        "project_repo_rev": git_rev(
            Path(os.environ.get("WM_CANDIDATE_SELECTION_PROJECT_ROOT", Path.cwd()))
        ),
        "project_repo_dirty": git_dirty(
            Path(os.environ.get("WM_CANDIDATE_SELECTION_PROJECT_ROOT", Path.cwd()))
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(
        '[dexwm extract] done - '
        f"{N} windows in {elapsed_total:.1f}s  ({manifest['windows_per_sec']:.1f} win/s)"
    )
    return output_dir


def _infer_embedding_dim(model: DexWMWrapper, *, image_size: int) -> int:
    import torch

    with torch.no_grad():
        dummy = torch.zeros(
            (1, 3, int(image_size), int(image_size)), dtype=torch.float32, device=model._device
        )
        emb = model.encode(dummy)
    if emb.ndim < 2:
        raise ValueError(f"Unexpected DexWM encoder output shape: {tuple(emb.shape)}")
    return int(emb.shape[-1])


def _window_field(window: Any, key: str, default: Any = None) -> Any:
    if isinstance(window, dict):
        return window.get(key, default)
    return getattr(window, key, default)


def _window_matches_split(window: Any, split: str) -> bool:
    window_split = _window_field(window, "split", None)
    if window_split is None:
        return True
    return str(window_split) == str(split)


def _window_id(window: Any, row_idx: int) -> str:
    explicit = _window_field(window, "window_id", None)
    if explicit:
        return str(explicit)
    task = _window_field(window, "task", "")
    episode_id = _window_field(window, "episode_id", "")
    t0 = _window_field(window, "t0", _window_field(window, "t_start", None))
    if task and episode_id and t0 is not None:
        return f"{task}/{episode_id}/{int(t0)}"
    return f"w{row_idx}"


def _load_last_obs_frame(
    window: Any, *, image_size: int, offsets_seen: set[int] | None = None
) -> np.ndarray:
    """Load the last observation frame from a window object as (H, W, 3) uint8."""
    video_path = (
        _window_field(window, "mp4_path", None)
        or _window_field(window, "video_path", None)
        or _window_field(window, "rgb_path", "")
    )
    obs_len = int(_window_field(window, "obs_len", 16))
    t_start = int(_window_field(window, "t0", _window_field(window, "t_start", 0)))
    # Use last frame of observation window
    frame_idx = t_start + obs_len - 1
    if offsets_seen is not None:
        offsets_seen.add(int(obs_len) - 1)

    try:
        frames = extract_frames_opencv(
            mp4_path=Path(str(video_path)),
            frame_indices=[frame_idx],
            target_shape=(image_size, image_size),
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to decode DexWM support frame {frame_idx} from {video_path}"
        ) from exc
    if len(frames) != 1:
        raise RuntimeError(f"DexWM support decode returned {len(frames)} frames for {video_path}")
    return np.asarray(frames[0], dtype=np.uint8)
