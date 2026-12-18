from dataclasses import replace
from pathlib import Path

import pytest

from wm_candidate_selection.world_model.dexwm.native_eval import (
    DexWMNativeEvalConfig,
    _apply_shard,
    run_dexwm_native_eval,
)


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"mode": "invalid"}, "native mode"),
        ({"dp_branch": "b4"}, "dp_branch"),
        ({"num_shards": 0}, "num_shards"),
        ({"num_shards": 2, "shard_index": 2}, "shard_index"),
        ({"candidate_batch_size": 0}, "candidate_batch_size"),
        ({"dp_branch": "b3", "diffusion_candidates_run_dir": Path("unused")}, "support-split-role"),
    ],
)
def test_native_runner_validates_before_model_or_data(overrides, message):
    config = DexWMNativeEvalConfig(
        split="test",
        baseline_run_dir=Path("unused"),
        checkpoint_path=Path("unused"),
        windows_pkl=Path("unused"),
        output_root=Path("unused"),
    )
    with pytest.raises(ValueError, match=message):
        run_dexwm_native_eval(replace(config, **overrides))


def test_shards_preserve_order_and_partition_all_windows():
    ids = [f"w{i}" for i in range(7)]
    parts = [_apply_shard(ids, num_shards=3, shard_index=i) for i in range(3)]
    assert parts == [["w0", "w3", "w6"], ["w1", "w4"], ["w2", "w5"]]
    assert sorted(w for part in parts for w in part) == sorted(ids)


def test_native_contract_records_variable_k_thesis_b3_and_rejects_transductive_default():
    from wm_candidate_selection.world_model.dexwm.native_eval import _dexwm_contract_fields

    config = DexWMNativeEvalConfig(
        split="test",
        baseline_run_dir=Path("unused"),
        checkpoint_path=Path("unused"),
        windows_pkl=Path("unused"),
        output_root=Path("unused"),
        dp_branch="b3",
        diffusion_candidates_run_dir=Path("unused"),
        support_split_role="training_only",
    )
    fields = _dexwm_contract_fields(config, dp_branch="b3", k=8, overlap=0)
    assert fields["eligible_candidate_indices"] == list(range(1, 8))
    assert fields["observation_frame_offsets"] == [15]
    assert fields["candidate_selection_uses_future_frames"] is False
    with pytest.raises(ValueError, match="allow-transductive-support"):
        run_dexwm_native_eval(replace(config, support_split_role="evaluation_transductive"))
