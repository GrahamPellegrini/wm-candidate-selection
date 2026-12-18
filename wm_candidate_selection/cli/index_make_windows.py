"""Index paired EgoDex episodes using the retained length and window builders."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", "--data_dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--length-key", default="transforms/rightHand")
    parser.add_argument("--obs-len", type=int, default=16)
    parser.add_argument("--pred-len", type=int, default=16)
    parser.add_argument("--stride", type=int, default=128)
    args = parser.parse_args()
    if min(args.obs_len, args.pred_len, args.stride) <= 0:
        parser.error("observation, prediction and stride lengths must be positive")
    from wm_candidate_selection.data.hdf5_io import compute_episode_lengths
    from wm_candidate_selection.data.indexer import (
        build_window_index,
        discover_episodes,
        write_inventory_csv,
    )

    episodes, missing = discover_episodes(args.data_dir.resolve())
    if not episodes:
        raise ValueError("No paired EgoDex episodes found")
    lengths = compute_episode_lengths(episodes, transform_key=args.length_key)
    windows = build_window_index(episodes, lengths, args.obs_len, args.pred_len, args.stride)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_inventory_csv(episodes, args.output_dir / "inventory.csv")
    (args.output_dir / "episode_lengths.json").write_text(
        json.dumps({f"{task}/{ep}": n for (task, ep), n in lengths.items()}, indent=2) + "\n"
    )
    output = args.output_dir / f"windows_obs{args.obs_len}_pred{args.pred_len}_s{args.stride}.pkl"
    temporary = output.with_suffix(".pkl.tmp")
    with temporary.open("wb") as handle:
        pickle.dump(windows, handle)
    temporary.replace(output)
    print(json.dumps({"windows": len(windows), "unpaired": missing, "index": str(output)}))


if __name__ == "__main__":
    main()
