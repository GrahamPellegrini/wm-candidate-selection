import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

from wm_candidate_selection.world_model.vjepa2_ac.ac_model import ActionConditionedTransition
from wm_candidate_selection.world_model.vjepa2_ac.act_adapter import (
    ActWorldModelAdapter,
    AdapterConfig,
    load_adapter_config,
)


def test_cpu_checkpoint_contract_and_ensemble(tmp_path):
    cfg = dict(latent_dim=2, action_dim=18, mask_dim=3, hidden_dim=4, dropout=0.0)
    paths = []
    for i in range(2):
        model = ActionConditionedTransition(**cfg)
        for parameter in model.parameters():
            parameter.data.zero_()
        model.net[-1].bias.data.fill_(float(i * 2))
        path = tmp_path / f"member{i}.pt"
        torch.save(dict(config=cfg, model_state_dict=model.state_dict()), path)
        paths.append(path)
    config = AdapterConfig(
        checkpoint=paths[0],
        latent_dim=2,
        action_dim=18,
        mask_dim=3,
        member_checkpoints=tuple(paths),
    )
    contract = tmp_path / "adapter.json"
    contract.write_text(json.dumps(asdict(config), default=str))
    adapter = ActWorldModelAdapter.from_adapter_json(contract, device="cpu")
    latent = np.zeros((3, 2), dtype=np.float32)
    actions = np.zeros((3, 18), dtype=np.float32)
    masks = np.zeros((3, 3), dtype=np.float32)
    mean, uncertainty = adapter.predict_next_latent_batch_with_uncertainty(
        latent_t=latent, action_delta=actions, mask_vec=masks
    )
    np.testing.assert_array_equal(mean, np.ones((3, 2)))
    np.testing.assert_array_equal(uncertainty, np.ones(3))
    with pytest.raises(ValueError, match="action_delta"):
        adapter.predict_next_latent_batch(
            latent_t=latent, action_delta=actions[:, :7], mask_vec=masks
        )
    single = ActWorldModelAdapter(
        config=AdapterConfig(checkpoint=paths[0], latent_dim=2, action_dim=18, mask_dim=3),
        device="cpu",
    )
    _, uncertainty = single.predict_next_latent_batch_with_uncertainty(
        latent_t=latent, action_delta=actions, mask_vec=masks
    )
    np.testing.assert_array_equal(uncertainty, np.zeros(3))


def test_unknown_contract_fails(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"schema_version":"unknown"}')
    with pytest.raises(ValueError, match="schema"):
        load_adapter_config(path)
