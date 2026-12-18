import numpy as np

from wm_candidate_selection.world_model.vjepa2_ac.training_io import TransitionPair, _split_pairs


def test_frozen_episode_split():
    pairs = [TransitionPair(0, 1, np.zeros(2), np.zeros(3), "t", ep) for ep in ("a", "b")]
    train, val, info = _split_pairs(pairs, val_ratio=0.5, seed=7, eval_episode_ids={"t/b"})
    assert [p.episode_id for p in train] == ["a"]
    assert [p.episode_id for p in val] == ["b"]
