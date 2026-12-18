"""Load V-JEPA2 (no AC) model and scorer."""

from __future__ import annotations

from pathlib import Path

from wm_candidate_selection.world_model.vjepa2_ac.act_adapter import ActWorldModelAdapter
from wm_candidate_selection.world_model.vjepa2_no_ac.scorer import Vjepa2NoAcScorer


def load_vjepa2_no_ac_scorer(
    adapter_json_path: str | Path,
    device: str = "cuda",
) -> Vjepa2NoAcScorer:
    """Load V-JEPA2 (no AC) scorer.

    Reuses the same V-JEPA2 + action head adapter weights but ignores action conditioning
    during scoring (passes zero actions to demonstrate that action conditioning
    is necessary for discriminative planning).

    Args:
        adapter_json_path: Path to ActWorldModelAdapter JSON config
        device: Device to load model on

    Returns:
        Vjepa2NoAcScorer instance ready for scoring
    """
    adapter = ActWorldModelAdapter.from_adapter_json(Path(adapter_json_path), device=device)
    return Vjepa2NoAcScorer(adapter=adapter)
