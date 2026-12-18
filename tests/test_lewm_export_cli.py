"""Episode sharding preserves whole episodes without splitting an episode."""

from wm_candidate_selection.cli.lewm_export_helpers import _build_shard_plan


def test_shard_plan_preserves_each_episode_once():
    episodes = [
        {"task": "t", "episode_id": str(i), "kept_frames": 10 + i, "rows": 10 + i} for i in range(7)
    ]
    shards = _build_shard_plan(episodes, num_shards=3)
    actual = [episode for shard in shards for episode in shard]
    assert len(shards) == 3
    assert sorted(e["episode_id"] for e in actual) == [str(i) for i in range(7)]
