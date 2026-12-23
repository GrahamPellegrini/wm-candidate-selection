"""Build lewm support bank: command arguments and benchmark operation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from wm_candidate_selection.world_model.evaluation_contract import file_sha256
from wm_candidate_selection.world_model.lewm.runtime import (
    _normalize_pixels,
    align_window_to_export,
    load_causal_lewm_runtime,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Encode a disjoint training-only LeWM latent support bank"
    )
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--action-stats", type=Path, required=True)
    parser.add_argument("--support-selection", type=Path, required=True)
    parser.add_argument("--diagnostic-episode-ids", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--obs-len", type=int, default=16)
    parser.add_argument("--pred-len", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    diagnostic_episodes = {
        line.strip()
        for line in args.diagnostic_episode_ids.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    rows = [
        json.loads(line)
        for line in args.support_selection.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    support_episodes = {f"{row['meta']['task']}/{row['meta']['episode_id']}" for row in rows}
    overlap = diagnostic_episodes.intersection(support_episodes)
    if overlap:
        raise ValueError(f"Support overlaps diagnostic episodes: {sorted(overlap)[:5]}")
    runtime = load_causal_lewm_runtime(
        pilot_dir=args.pilot_dir, export_dir=args.export_dir, action_stats_path=args.action_stats
    )
    pixels: list[np.ndarray] = []
    window_ids: list[str] = []
    for row in rows:
        meta = row["meta"]
        task = str(meta["task"])
        episode_id = str(meta["episode_id"])
        t0 = int(meta["t0"])
        episode_row = align_window_to_export(
            runtime,
            task=task,
            episode_id=episode_id,
            t0=t0,
            obs_len=int(args.obs_len),
            pred_len=int(args.pred_len),
        )
        if episode_row is None:
            raise ValueError(f"Support window is not covered: {row['window_id']}")
        rel_start = t0 - episode_row.source_frame_start
        terminal_index = episode_row.offset + rel_start + int(args.obs_len) + int(args.pred_len) - 1
        pixel = np.asarray(runtime.h5file["pixels"][terminal_index : terminal_index + 1])
        if pixel.shape[0] != 1:
            raise ValueError(f"Missing support terminal frame: {row['window_id']}")
        pixels.append(pixel[0])
        window_ids.append(str(row["window_id"]))
    latent_batches: list[np.ndarray] = []
    for start in range(0, len(pixels), int(args.batch_size)):
        batch = np.stack(pixels[start : start + int(args.batch_size)], axis=0)
        normalized = _normalize_pixels(batch).squeeze(0).unsqueeze(1).to(runtime.device)
        with torch.no_grad():
            encoded = runtime.model.encode({"pixels": normalized})
        latent = encoded["emb"][:, -1, :].detach().cpu().numpy().astype(np.float32, copy=False)
        if not np.all(np.isfinite(latent)):
            raise RuntimeError("LeWM support encoder produced non-finite latents")
        latent_batches.append(latent)
    support_latents = np.concatenate(latent_batches, axis=0)
    if support_latents.shape[0] != len(rows):
        raise RuntimeError("LeWM support-bank row count mismatch")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    latent_path = args.output_dir / "support_latents.npy"
    np.save(latent_path, support_latents)
    ids_path = args.output_dir / "window_ids.txt"
    ids_path.write_text("\n".join(window_ids) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": "wm_candidate_selection.lewm_causal_support_bank.v1",
        "support_role": "training_only",
        "support_rows": len(rows),
        "support_unique_episodes": len(support_episodes),
        "support_evaluation_episode_overlap_count": 0,
        "latent_dim": int(support_latents.shape[1]),
        "pilot_dir": str(args.pilot_dir),
        "pilot_manifest_sha256": file_sha256(args.pilot_dir / "manifest.json"),
        "export_dir": str(args.export_dir),
        "export_manifest_sha256": file_sha256(args.export_dir / "manifest.json"),
        "action_stats": str(args.action_stats),
        "action_stats_sha256": file_sha256(args.action_stats),
        "support_selection_sha256": file_sha256(args.support_selection),
        "diagnostic_episode_ids_sha256": file_sha256(args.diagnostic_episode_ids),
        "support_latents_sha256": file_sha256(latent_path),
        "window_ids_sha256": file_sha256(ids_path),
        "candidate_selection_uses_future_frames": False,
        "candidate_selection_uses_target_actions": False,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output_dir)


if __name__ == "__main__":
    main()
