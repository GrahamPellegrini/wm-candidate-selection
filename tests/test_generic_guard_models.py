"""Check baseline causality and early rejection of incompatible DexWM input."""

from argparse import Namespace

import pytest

from wm_candidate_selection.cli.generic_guard_models import _load_scorer
from wm_candidate_selection.world_model.scorer_base import scorer_information_access


def test_baseline_scorer_is_causal():
    scorer = _load_scorer(Namespace(scorer="none"), "cpu", {})
    assert scorer_information_access(scorer).is_causal
    assert scorer.score_candidates(candidates=[1, 2, 3])["scores"].tolist() == [0, 0, 0]


def test_generic_dexwm_rejected():
    with pytest.raises(RuntimeError, match="DexWM is blocked"):
        _load_scorer(Namespace(scorer="dexwm"), "cpu", {})
