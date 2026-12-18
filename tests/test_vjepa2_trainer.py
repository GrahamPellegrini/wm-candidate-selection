import numpy as np
import pytest
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from wm_candidate_selection.world_model.vjepa2_ac.ac_model import ActionConditionedTransition
from wm_candidate_selection.world_model.vjepa2_ac.trainer import (
    DeterministicExposureSampler,
    TransitionDataset,
    _run_epoch,
)
from wm_candidate_selection.world_model.vjepa2_ac.training_io import TransitionPair


def test_exact_exposure_partition():
    kwargs = dict(dataset_size=3, global_items=10, seed=7, world_size=2)
    a = list(DeterministicExposureSampler(rank=0, **kwargs))
    b = list(DeterministicExposureSampler(rank=1, **kwargs))
    assert len(a) == len(b) == 5
    assert a == list(DeterministicExposureSampler(rank=0, **kwargs))
    with pytest.raises(ValueError, match="divisible"):
        DeterministicExposureSampler(dataset_size=3, global_items=5, seed=7, rank=0, world_size=2)


def test_cpu_optimizer_step():
    torch.manual_seed(7)
    embeddings = np.arange(12, dtype=np.float32).reshape(3, 4) / 12
    pairs = [
        TransitionPair(
            i, i + 1, np.ones(2, dtype=np.float32), np.zeros(3, dtype=np.float32), "t", "e"
        )
        for i in range(2)
    ]
    loader = DataLoader(TransitionDataset(embeddings=embeddings, pairs=pairs), batch_size=2)
    model = ActionConditionedTransition(
        latent_dim=4, action_dim=2, mask_dim=3, hidden_dim=8, dropout=0.0
    )
    before = model.net[0].weight.detach().clone()
    stats = _run_epoch(
        model=model,
        loader=loader,
        device=torch.device("cpu"),
        cosine_weight=0.1,
        epoch=1,
        total_epochs=1,
        optimizer=AdamW(model.parameters(), lr=0.01),
        show_progress=False,
    )
    assert stats["steps"] == 1 and stats["items"] == 2
    assert np.isfinite(stats["loss"])
    assert not torch.equal(before, model.net[0].weight)
