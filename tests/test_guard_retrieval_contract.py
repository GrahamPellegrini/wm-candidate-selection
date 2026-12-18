from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wm_candidate_selection.world_model.support_bank import ExactGlobalLatentRetriever
from wm_candidate_selection.world_model.vjepa2_ac.guard_utils import (
    compute_term_calibration,
    select_retrieval_candidates,
)


def test_global_scalar_matches_existing_batched_retriever():
    rng = np.random.default_rng(42)
    entries = [
        SimpleNamespace(task=f"task{i % 3}", latent=rng.normal(size=4).astype(np.float32))
        for i in range(13)
    ]
    query = rng.normal(size=(5, 4)).astype(np.float32)
    batch = ExactGlobalLatentRetriever(entries, device=torch.device("cpu")).select_batch(
        query, topk=3
    )
    for q, expected in zip(query, batch):
        found = select_retrieval_candidates(
            current_latent=q,
            current_state=np.zeros(1),
            current_mask=np.zeros(1),
            task="ignored",
            entries=entries,
            task_to_indices={},
            topk=3,
            retrieval_metric="latent",
            retrieval_scope="global",
        )
        assert [id(e) for e in found] == [id(e) for e in expected]
    with pytest.raises(ValueError, match="retrieval_scope"):
        select_retrieval_candidates(
            current_latent=query[0],
            current_state=np.zeros(1),
            current_mask=np.zeros(1),
            task="",
            entries=[],
            task_to_indices={},
            topk=3,
            retrieval_metric="latent",
            retrieval_scope="invalid",
        )


def test_calibration_handles_empty_and_constant_terms():
    stats = compute_term_calibration({"empty": [], "constant": [3.0, 3.0]})
    assert stats["empty"] == {"mean": 0.0, "std": 1.0}
    assert stats["constant"]["mean"] == 3.0
    assert stats["constant"]["std"] == pytest.approx(1e-6)
