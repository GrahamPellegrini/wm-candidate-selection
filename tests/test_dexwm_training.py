"""CPU smoke of the wrapper with a miniature external training fixture.

The fixture takes a real optimizer step, but is not the native DexWM network.
"""

import json
from dataclasses import replace

import pytest
import torch
import yaml

from wm_candidate_selection.world_model.dexwm.training import (
    DexWMTrainingConfig,
    _assert_convergence_patch,
    _build_train_command,
    run_dexwm_training,
)


def test_cpu_external_step_and_config(tmp_path):
    repo = tmp_path / "upstream"
    (repo / "models").mkdir(parents=True)
    (repo / "models/model.py").write_text(
        "# def forward_from_emb action_diff=False wact_extracted_dispatch\n"
    )
    # These are the required external ABI markers, intentionally kept unchanged.
    markers = (
        "max_train_batches total=num_steps final_emb_loss= final_kp_loss= final_loss= "
        "extracted_train_dir ExtractedWMDataset action_diff "
        "Always persist the final incorporated optimizer update "
        "wact_extracted_dispatch rank_sync_check="
    )
    (repo / "train_wm.py").write_text(
        "# "
        + markers
        + """
import argparse
from pathlib import Path
import torch
parser = argparse.ArgumentParser()
parser.add_argument('--config')
parser.add_argument('--job_dir')
args = parser.parse_args()
model = torch.nn.Linear(2, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
loss = model(torch.ones(1, 2)).square().mean()
loss.backward()
optimizer.step()
out = Path(args.job_dir) / 'checkpoints'
out.mkdir()
torch.save({'train_steps': 0, 'model': model.state_dict()}, out / 'tiny.pt')
print('cpu_optimizer_steps=1')
"""
    )
    data = tmp_path / "egodex"
    data.mkdir()
    config = DexWMTrainingConfig(
        split_name="train_part1",
        output_root=tmp_path / "out",
        run_name="tiny",
        repo_dir=repo,
        egodex_train_dir=data,
        max_train_batches=1,
        batch_size=1,
        num_workers=0,
        hidden_dim=8,
        depth=1,
        num_heads=1,
    )
    directory = run_dexwm_training(config)
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["upstream_status"] == "completed"
    assert "cpu_optimizer_steps=1" in (directory / "upstream_train.log").read_text()
    assert torch.load(manifest["latest_checkpoint"], weights_only=True)["train_steps"] == 0
    upstream = yaml.safe_load((directory / "dexwm_config.yaml").read_text())
    assert upstream["train"]["max_train_batches"] == 1
    assert upstream["train"]["do_eval"] is False
    assert upstream["model"]["hidden_dim"] == 8
    command = _build_train_command(replace(config, devices=2), directory / "config", directory)
    assert command[:4] == ["torchrun", "--standalone", "--nnodes=1", "--nproc-per-node=2"]
    with pytest.raises(ValueError, match="requires --egodex-val-dir"):
        run_dexwm_training(replace(config, do_eval=True))
    with pytest.raises(ValueError, match="start from scratch"):
        run_dexwm_training(replace(config, fixed_exposure_items=100, resume=tmp_path / "ckpt"))
    (repo / "train_wm.py").write_text("model.module.forward_from_emb")
    with pytest.raises(RuntimeError, match="DDP-bypassing"):
        _assert_convergence_patch(repo)
