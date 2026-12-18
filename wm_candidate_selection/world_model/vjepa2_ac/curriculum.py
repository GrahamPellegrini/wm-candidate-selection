from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from wm_candidate_selection.data.pipeline import load_windows
from wm_candidate_selection.evaluation.run_io import load_episode_split_manifest
from wm_candidate_selection.world_model.evaluation_contract import file_sha256
from wm_candidate_selection.world_model.vjepa2_ac.io import load_manifest


def _episode_ids(windows_pkl: Path) -> set[str]:
    return {f"{window.task}/{window.episode_id}" for window in load_windows(Path(windows_pkl))}


def _write_allowlist(path: Path, episode_ids: Iterable[str]) -> dict[str, Any]:
    rows = sorted({str(item) for item in episode_ids})
    if not rows:
        raise ValueError(f"Refusing to write empty curriculum allowlist: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{row}\n" for row in rows), encoding="utf-8")
    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "num_episodes": int(len(rows)),
    }


def prepare_curriculum_pilot(
    *,
    part1_windows_pkl: Path,
    part1_2_windows_pkl: Path,
    part1_2_3_windows_pkl: Path,
    final_extraction_dir: Path,
    episode_split_manifest: Path,
    output_dir: Path,
    seeds: tuple[int, ...],
    stage_exposure_items: int,
) -> Path:
    extraction_manifest_path = Path(final_extraction_dir) / "manifest.json"
    extraction_manifest = load_manifest(extraction_manifest_path)
    if str(extraction_manifest.get("split_name", "")) != "train_part1_2_3":
        raise ValueError("Pilot requires the final cumulative training extraction")

    split = load_episode_split_manifest(episode_split_manifest)
    frozen_train = {str(item) for item in split.get("train_episode_ids", [])}
    frozen_val = {str(item) for item in split.get("eval_episode_ids", [])}
    if not frozen_train or not frozen_val:
        raise ValueError("Pilot requires non-empty frozen train and validation episode sets")
    if frozen_train & frozen_val:
        raise ValueError("Frozen train and validation episodes overlap")

    stage1 = _episode_ids(part1_windows_pkl)
    stage2 = _episode_ids(part1_2_windows_pkl)
    stage3 = _episode_ids(part1_2_3_windows_pkl)
    if not stage1 < stage2 or not stage2 < stage3:
        raise ValueError("Expected strict cumulative nesting: part1 < part1_2 < part1_2_3")
    if (frozen_train | frozen_val) - stage3:
        raise ValueError("Frozen split contains episodes absent from final cumulative windows")

    pools = {
        "cumulative_stage1": stage1 & frozen_train,
        "cumulative_stage2": stage2 & frozen_train,
        "cumulative_stage3": stage3 & frozen_train,
        "delta_stage1": stage1 & frozen_train,
        "delta_stage2": (stage2 - stage1) & frozen_train,
        "delta_stage3": (stage3 - stage2) & frozen_train,
        "validation_stage1": stage1 & frozen_val,
        "validation_stage2": (stage2 - stage1) & frozen_val,
        "validation_stage3": (stage3 - stage2) & frozen_val,
    }
    root = Path(output_dir)
    allowlists = {
        name: _write_allowlist(root / "allowlists" / f"{name}.txt", values)
        for name, values in pools.items()
    }

    conditions = {
        "A": [
            {
                "dataset_stage": 3,
                "pool": "cumulative_stage3",
                "exposure_items": int(stage_exposure_items),
            }
        ],
        "B": [
            {
                "dataset_stage": 3,
                "pool": "cumulative_stage3",
                "exposure_items": int(stage_exposure_items) * 3,
            }
        ],
        "C": [
            {
                "dataset_stage": stage,
                "pool": f"cumulative_stage{stage}",
                "exposure_items": int(stage_exposure_items),
            }
            for stage in (1, 2, 3)
        ],
        "D": [
            {
                "dataset_stage": stage,
                "pool": f"delta_stage{stage}",
                "exposure_items": int(stage_exposure_items),
            }
            for stage in (1, 2, 3)
        ],
    }
    payload = {
        "schema_version": "wm_candidate_selection.vjepa2_ac_curriculum_pilot.v1",
        "purpose": "training-validation protocol selection; canonical test use prohibited",
        "conditions": {
            "A": "independent final-cumulative 100k",
            "B": "independent final-cumulative 300k compute control",
            "C": "warm-start cumulative replay 3x100k",
            "D": "warm-start delta-only 3x100k forgetting diagnostic",
        },
        "seeds": [int(seed) for seed in seeds],
        "stage_exposure_items": int(stage_exposure_items),
        "final_extraction_dir": str(final_extraction_dir),
        "final_extraction_manifest_sha256": file_sha256(extraction_manifest_path),
        "source_build_id": str(extraction_manifest.get("build_id")),
        "final_windows_pkl": str(part1_2_3_windows_pkl),
        "episode_split_manifest": str(episode_split_manifest),
        "episode_split_manifest_sha256": file_sha256(episode_split_manifest),
        "num_frozen_train_episodes": int(len(frozen_train)),
        "num_frozen_validation_episodes": int(len(frozen_val)),
        "allowlists": allowlists,
        "condition_stages": conditions,
    }
    root.mkdir(parents=True, exist_ok=True)
    spec_path = root / "pilot_spec.json"
    spec_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return spec_path
