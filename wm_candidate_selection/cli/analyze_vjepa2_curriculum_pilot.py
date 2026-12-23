"""Analyze vjepa2 curriculum pilot: command arguments and benchmark operation."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from wm_candidate_selection.policy.shared.constants import DEFAULT_ACTION_KEYS
from wm_candidate_selection.world_model.evaluation_contract import file_sha256
from wm_candidate_selection.world_model.vjepa2_ac.ac_model import ActionConditionedTransition
from wm_candidate_selection.world_model.vjepa2_ac.training_io import load_transition_bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyse final A/B/C/D V-JEPA2-AC checkpoints on frozen validation strata"
    )
    parser.add_argument("--pilot-spec", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    return parser.parse_args()


def _read_ids(path: Path) -> set[str]:
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _bootstrap_ci(group_means: list[float], *, replicates: int, seed: int) -> list[float | None]:
    if not group_means:
        return [None, None]
    values = np.asarray(group_means, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    chunks = []
    remaining = int(replicates)
    while remaining > 0:
        count = min(64, remaining)
        chunks.append(rng.choice(values, size=(count, len(values)), replace=True).mean(axis=1))
        remaining -= count
    draws = np.concatenate(chunks)
    low, high = np.quantile(draws, [0.025, 0.975])
    return [float(low), float(high)]


def _checkpoint_path(
    runs_root: Path, condition: str, seed: int, build_id: str
) -> tuple[Path, Path]:
    final_stage = 1 if condition in {"A", "B"} else 3
    slug = f"condition_{condition.lower()}_seed_{seed}_stage_{final_stage}"
    root = (
        runs_root / f"condition_{condition}" / f"seed_{seed}" / "train_part1_2_3" / slug / build_id
    )
    return (root / "best.pt", root / "manifest.json")


def main() -> None:
    args = parse_args()
    spec = json.loads(args.pilot_spec.read_text(encoding="utf-8"))
    allowlists = spec["allowlists"]
    validation_stage = {}
    for stage in (1, 2, 3):
        ids = _read_ids(Path(allowlists[f"validation_stage{stage}"]["path"]))
        for episode_id in ids:
            if episode_id in validation_stage:
                raise ValueError(f"Validation episode appears in multiple strata: {episode_id}")
            validation_stage[episode_id] = stage
    bundle = load_transition_bundle(
        split_name="train_part1_2_3",
        world_model_dir=Path(spec["final_extraction_dir"]),
        windows_pkl=Path(spec["final_windows_pkl"]),
        action_repr="policy_state_delta",
        action_keys=tuple(DEFAULT_ACTION_KEYS),
        obs_len=16,
        pred_len=16,
        val_ratio=0.1,
        max_pairs=None,
        seed=42,
        episode_split_manifest=Path(spec["episode_split_manifest"]),
        transition_pairs_cache=Path(args.pilot_spec).parent
        / "cache"
        / "final_transition_pairs.pkl",
    )
    pair_strata = [
        validation_stage.get(f"{pair.task}/{pair.episode_id}") for pair in bundle.val_pairs
    ]
    if any((stage is None for stage in pair_strata)):
        raise ValueError("At least one validation pair has no task-introduction stratum")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    detailed: list[dict[str, Any]] = []
    for condition in ("A", "B", "C", "D"):
        for seed in spec["seeds"]:
            checkpoint_path, manifest_path = _checkpoint_path(
                Path(args.runs_root), condition, int(seed), str(spec["source_build_id"])
            )
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            config = checkpoint["config"]
            model = ActionConditionedTransition(
                latent_dim=int(config["latent_dim"]),
                action_dim=int(config["action_dim"]),
                mask_dim=int(config["mask_dim"]),
                hidden_dim=int(config["hidden_dim"]),
                dropout=float(config["dropout"]),
            ).to(device)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            losses: dict[str, list[tuple[str, str, float, float, float]]] = defaultdict(list)
            with torch.no_grad():
                for start in range(0, len(bundle.val_pairs), int(args.batch_size)):
                    pairs = bundle.val_pairs[start : start + int(args.batch_size)]
                    z_curr = torch.from_numpy(
                        np.stack(
                            [
                                np.asarray(bundle.embeddings[pair.idx_curr], dtype=np.float32)
                                for pair in pairs
                            ]
                        )
                    ).to(device)
                    z_next = torch.from_numpy(
                        np.stack(
                            [
                                np.asarray(bundle.embeddings[pair.idx_next], dtype=np.float32)
                                for pair in pairs
                            ]
                        )
                    ).to(device)
                    action = torch.from_numpy(np.stack([pair.action_vec for pair in pairs])).to(
                        device
                    )
                    mask = torch.from_numpy(np.stack([pair.mask_vec for pair in pairs])).to(device)
                    pred = model(z_curr, action, mask)
                    mse = F.mse_loss(pred, z_next, reduction="none").mean(dim=-1)
                    cos = 1.0 - F.cosine_similarity(pred, z_next, dim=-1)
                    loss = mse + 0.1 * cos
                    for offset, pair in enumerate(pairs):
                        stage = int(pair_strata[start + offset])
                        row = (
                            f"{pair.task}/{pair.episode_id}",
                            pair.task,
                            float(loss[offset].item()),
                            float(mse[offset].item()),
                            float(cos[offset].item()),
                        )
                        losses["all"].append(row)
                        losses[f"part{stage}"].append(row)
            run_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for stratum in ("all", "part1", "part2", "part3"):
                values = losses[stratum]
                by_episode: dict[str, list[float]] = defaultdict(list)
                by_task: dict[str, list[float]] = defaultdict(list)
                for episode_id, task, loss, _, _ in values:
                    by_episode[episode_id].append(loss)
                    by_task[task].append(loss)
                episode_means = [float(np.mean(items)) for items in by_episode.values()]
                task_means = [float(np.mean(items)) for items in by_task.values()]
                detailed.append(
                    {
                        "condition": condition,
                        "seed": int(seed),
                        "stratum": stratum,
                        "pairs": int(len(values)),
                        "episodes": int(len(by_episode)),
                        "tasks": int(len(by_task)),
                        "loss": float(np.mean([item[2] for item in values])),
                        "mse": float(np.mean([item[3] for item in values])),
                        "cosine_distance": float(np.mean([item[4] for item in values])),
                        "episode_macro_loss": float(np.mean(episode_means)),
                        "episode_macro_bootstrap_95ci": _bootstrap_ci(
                            episode_means,
                            replicates=int(args.bootstrap_replicates),
                            seed=int(seed) * 10 + len(detailed),
                        ),
                        "task_macro_loss": float(np.mean(task_means)),
                        "task_macro_bootstrap_95ci": _bootstrap_ci(
                            task_means,
                            replicates=int(args.bootstrap_replicates),
                            seed=int(seed) * 100 + len(detailed),
                        ),
                        "checkpoint": str(checkpoint_path),
                        "checkpoint_sha256": file_sha256(checkpoint_path),
                        "lifetime_exposure": int(run_manifest["train_items_consumed_lifetime"]),
                    }
                )
    summary: list[dict[str, Any]] = []
    for condition in ("A", "B", "C", "D"):
        for stratum in ("all", "part1", "part2", "part3"):
            rows = [
                row
                for row in detailed
                if row["condition"] == condition and row["stratum"] == stratum
            ]
            values = [float(row["loss"]) for row in rows]
            summary.append(
                {
                    "condition": condition,
                    "stratum": stratum,
                    "seeds": int(len(values)),
                    "loss_mean": float(np.mean(values)),
                    "loss_sd": float(np.std(values, ddof=1)),
                    "seed_values": values,
                }
            )
    payload = {
        "schema_version": "wm_candidate_selection.vjepa2_ac_curriculum_analysis.v1",
        "scope": "training-derived frozen validation only; canonical test not used",
        "pilot_spec": str(args.pilot_spec),
        "pilot_spec_sha256": file_sha256(args.pilot_spec),
        "bootstrap_replicates": int(args.bootstrap_replicates),
        "detailed": detailed,
        "summary": summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
