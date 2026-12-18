from wm_candidate_selection.world_model.vjepa2_ac.common import slugify


def test_slugify():
    assert slugify("Train Part/1 !") == "train-part-1"
    assert slugify(" ! ", fallback="empty") == "empty"
