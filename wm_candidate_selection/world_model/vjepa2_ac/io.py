from __future__ import annotations

import json  # Parse semantic and OPE JSONL artifacts.
import pickle  # Load windows index pickle file.
from dataclasses import dataclass  # Keep row payloads typed and explicit.
from pathlib import Path  # Use pathlib for robust filesystem handling.
from typing import Any  # Allow flexible JSON payload typing where needed.

import numpy as np  # Validate semantic embedding artifact row counts.

from wm_candidate_selection.data.indexer import WindowRef  # Reuse canonical window reference type.
from wm_candidate_selection.utils.paths import (
    BenchmarkPaths,  # Resolve default runs roots from environment.
)


@dataclass(frozen=True)
class SemanticRow:
    window_id: str  # Canonical task/episode/t0 key used across all stages.
    task: str  # Task name for conditioning and diagnostics.
    episode_id: str  # Episode identifier for conditioning and diagnostics.
    t0: int  # Window start frame index.
    tags: dict[str, Any]  # Structured semantic tags emitted by semantic stage.
    caption: str  # Natural-language caption emitted by semantic stage.


@dataclass(frozen=True)
class PoseMaskSummary:
    window_id: str  # Canonical key used to join mask summary to semantic/window rows.
    num_frames: int  # Number of frames included in this mask row.
    num_boxes: int  # Total detected boxes across all frames.
    num_masks: int  # Total masks across all frames.


def _line_count(path: Path) -> int:
    with Path(path).open(
        "r", encoding="utf-8"
    ) as handle:  # Count rows for strict alignment checks.
        return sum(1 for _ in handle)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []  # Build ordered JSONL payload list preserving row order.
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()  # Drop whitespace for robust empty-line handling.
            if not line:
                continue  # Skip empty lines so count checks reflect actual rows.
            rows.append(json.loads(line))  # Parse JSON object per row.
    return rows


def _semantic_dir_is_complete(path: Path) -> bool:
    base = Path(path)  # Normalize semantic directory path.
    manifest_path = base / "manifest.json"  # Require manifest for provenance.
    emb_path = base / "embeddings.npy"  # Require embeddings for row cardinality.
    ids_path = base / "window_ids.txt"  # Require IDs for deterministic joins.
    meta_path = base / "meta.jsonl"  # Require metadata rows for strict validation.
    tags_path = base / "tags.jsonl"  # Require tags for semantic conditioning.
    captions_path = base / "captions.jsonl"  # Require captions for textual conditioning.
    required = [
        manifest_path,
        emb_path,
        ids_path,
        meta_path,
        tags_path,
        captions_path,
    ]  # Keep required list explicit for diagnostics.
    if not all(p.exists() for p in required):
        return False  # Reject incomplete semantic build directories.
    try:
        emb_rows = int(
            np.load(emb_path, mmap_mode="r").shape[0]
        )  # Read embedding row count from canonical artifact.
    except Exception:
        return False  # Reject unreadable embeddings file.
    if _line_count(ids_path) != emb_rows:
        return False  # Reject ID row mismatch.
    if _line_count(meta_path) != emb_rows:
        return False  # Reject metadata row mismatch.
    if _line_count(tags_path) != emb_rows:
        return False  # Reject tags row mismatch.
    if _line_count(captions_path) != emb_rows:
        return False  # Reject captions row mismatch.
    return True


def resolve_semantic_dir(split_name: str, semantic_dir: Path | None) -> Path:
    paths = BenchmarkPaths.from_env()  # Resolve runs root from runtime environment.
    if semantic_dir is not None:
        selected = Path(semantic_dir)  # Use explicit user path when provided.
        if not _semantic_dir_is_complete(selected):
            raise FileNotFoundError(
                f"Semantic directory is incomplete or inconsistent: {selected}"
            )  # Enforce strict semantic input integrity.
        return selected

    split_root = (
        paths.runs_root / "egodex" / "semantic" / split_name
    )  # Resolve semantic split root for latest selection.
    manifests = list(split_root.glob("*/*/manifest.json"))  # Enumerate candidate build manifests.
    candidates = [
        path.parent for path in manifests if _semantic_dir_is_complete(path.parent)
    ]  # Keep only fully complete semantic builds.
    if not candidates:
        raise FileNotFoundError(
            f"No complete semantic build found under: {split_root}"
        )  # Fail early when no valid semantic source exists.
    return max(candidates, key=lambda p: p.stat().st_mtime)  # Pick newest complete semantic build.


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )  # Parse JSON manifest payload as dict.


def load_semantic_rows(semantic_dir: Path) -> list[SemanticRow]:
    base = Path(semantic_dir)  # Normalize path for deterministic file access.
    ids_path = base / "window_ids.txt"  # Read canonical ID rows.
    meta_path = base / "meta.jsonl"  # Read metadata rows.
    tags_path = base / "tags.jsonl"  # Read tags rows.
    captions_path = base / "captions.jsonl"  # Read captions rows.

    window_ids = [
        line.strip() for line in ids_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]  # Parse and normalize non-empty IDs.
    meta_rows = _read_jsonl(meta_path)  # Parse metadata JSON rows.
    tags_rows = _read_jsonl(tags_path)  # Parse tags JSON rows.
    captions_rows = _read_jsonl(captions_path)  # Parse caption JSON rows.

    total = len(window_ids)  # Capture canonical row count from IDs.
    if not (len(meta_rows) == total == len(tags_rows) == len(captions_rows)):
        raise ValueError(
            f"Semantic row mismatch: ids={len(window_ids)} meta={len(meta_rows)} "
            f"tags={len(tags_rows)} captions={len(captions_rows)}"
        )  # Hard-fail on any semantic row misalignment.

    out: list[SemanticRow] = []  # Build typed semantic row list aligned by index.
    for idx, window_id in enumerate(window_ids):
        task, episode_id, t0_raw = window_id.split("/", 2)  # Decode canonical ID components.
        meta = meta_rows[idx]  # Resolve metadata row aligned by index.
        caption_obj = captions_rows[idx]  # Resolve caption row aligned by index.
        out.append(
            SemanticRow(
                window_id=window_id,  # Preserve canonical key.
                task=str(meta.get("task", task)),  # Prefer metadata task with ID fallback.
                episode_id=str(
                    meta.get("episode_id", episode_id)
                ),  # Prefer metadata episode with ID fallback.
                t0=int(meta.get("t0", int(t0_raw))),  # Prefer metadata t0 with ID fallback.
                tags=tags_rows[idx],  # Persist tags row unchanged for conditioning.
                caption=str(caption_obj.get("caption", "")),  # Persist caption text.
            )
        )
    return out


def load_windows_map(windows_pkl: Path) -> dict[str, WindowRef]:
    import sys

    class WindowPickleLoader:
        """Map historical pickle module references to the current structure."""

        def __init__(self, handle):
            self.handle = handle

        def find_module(self, fullname, path=None):
            if fullname == "wact" or fullname.startswith("wact."):
                return self
            return None

        def load_module(self, fullname):
            if fullname in sys.modules:
                return sys.modules[fullname]
            # Create a compatibility module for a legacy pickle prefix.
            import types

            stub = types.ModuleType(fullname)
            stub.__file__ = "<stub>"
            sys.modules[fullname] = stub
            return stub

    try:

        class CustomUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                # Map dead module paths to stub types
                if module.startswith("wact."):
                    # Create a simple object that has the needed attributes
                    class StubWindow:
                        pass

                    return StubWindow
                return super().find_class(module, name)

        with Path(windows_pkl).open("rb") as handle:
            unpickler = CustomUnpickler(handle)
            windows = unpickler.load()

        mapping: dict[str, WindowRef] = {}
        for window in windows:
            # Use getattr for robustness in case attributes are missing from stub
            task = getattr(window, "task", "unknown")
            episode_id = getattr(window, "episode_id", "0")
            t0 = getattr(window, "t0", 0)
            mp4_path = getattr(window, "mp4_path", "")

            if mp4_path:  # Only add if we have mp4_path
                mapping[f"{task}/{episode_id}/{int(t0)}"] = window

        return mapping
    except (ModuleNotFoundError, pickle.UnpicklingError, AttributeError):
        # Extraction skips windows needing video when the pickle cannot be loaded.
        return {}


def build_lean_rows_from_windows(windows_pkl: Path) -> list[SemanticRow]:
    windows_map = load_windows_map(Path(windows_pkl))
    rows: list[SemanticRow] = []
    for window_id, window in sorted(
        windows_map.items(), key=lambda item: (item[1].task, item[1].episode_id, int(item[1].t0))
    ):
        rows.append(
            SemanticRow(
                window_id=str(window_id),
                task=str(window.task),
                episode_id=str(window.episode_id),
                t0=int(window.t0),
                tags={},
                caption="",
            )
        )
    return rows


def _summarize_mask_row(payload: dict[str, Any]) -> PoseMaskSummary:
    frames = (
        payload.get("frames", []) if isinstance(payload, dict) else []
    )  # Read frame payload list when present.
    num_frames = len(frames) if isinstance(frames, list) else 0  # Count frames defensively.
    num_boxes = 0  # Track boxes across all frames for compact conditioning summary.
    num_masks = 0  # Track masks across all frames for compact conditioning summary.
    if isinstance(frames, list):
        for frame in frames:
            if not isinstance(frame, dict):
                continue  # Skip malformed frame rows.
            boxes = frame.get("boxes", [])  # Read boxes list if present.
            masks = frame.get("masks", [])  # Read masks list if present.
            if isinstance(boxes, list):
                num_boxes += len(boxes)  # Accumulate box counts.
            if isinstance(masks, list):
                num_masks += len(masks)  # Accumulate mask counts.
    return PoseMaskSummary(
        window_id=str(payload.get("window_id", "")),  # Normalize window key.
        num_frames=int(num_frames),  # Persist frame count.
        num_boxes=int(num_boxes),  # Persist box count.
        num_masks=int(num_masks),  # Persist mask count.
    )


def resolve_pose_dir(split_name: str, pose_dir: Path | None) -> Path | None:
    if pose_dir is not None:
        selected = Path(pose_dir)  # Use explicit OPE directory when provided.
        if not (selected / "manifest.json").exists():
            raise FileNotFoundError(
                f"Pose directory missing manifest.json: {selected}"
            )  # Fail early on invalid explicit path.
        return selected

    paths = BenchmarkPaths.from_env()  # Resolve runs root from runtime environment.
    split_root = paths.runs_root / "egodex" / "pose" / split_name  # Resolve OPE split root.
    manifests = list(split_root.glob("*/*/manifest.json"))  # Enumerate candidate OPE manifests.
    if not manifests:
        return None  # Keep masks optional when no OPE build exists.
    latest_manifest = max(
        manifests, key=lambda p: p.stat().st_mtime
    )  # Select latest OPE build by manifest mtime.
    return latest_manifest.parent


def load_pose_masks(pose_dir: Path | None) -> dict[str, PoseMaskSummary]:
    if pose_dir is None:
        return {}  # Return empty mapping when OPE artifacts are unavailable.

    masks_path = Path(pose_dir) / "masks.jsonl"  # Resolve expected OPE masks artifact path.
    if not masks_path.exists():
        return {}  # Return empty mapping when masks file is absent.

    out: dict[str, PoseMaskSummary] = {}  # Build per-window mask summary lookup.
    with masks_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()  # Normalize row text before parse.
            if not line:
                continue  # Skip empty lines.
            payload = json.loads(line)  # Parse OPE mask row payload.
            summary = _summarize_mask_row(payload)  # Convert verbose row to compact summary.
            if not summary.window_id:
                continue  # Skip malformed rows without canonical key.
            out[summary.window_id] = summary  # Keep latest occurrence per window ID.
    return out
