from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PolicyChunkEvalConfig:
    baseline_run_dir: str
    candidate_run_dir: str
    split: str = "train_part1"
    output_root: str | None = None
    windows_pkl: str | None = None
    window_ids_file: str | None = None
    limit_windows: int | None = None
    max_examples: int = 12
    single_window_index: int | None = None
    baseline_label: str = "baseline"
    candidate_label: str = "candidate"
    compare_act_chunks: bool = True
    require_window_ids_file: bool = False
