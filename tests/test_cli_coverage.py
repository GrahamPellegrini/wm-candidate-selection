"""Every advertised command resolves and can describe its arguments on CPU."""

import importlib

import pytest

from wm_candidate_selection.cli.runner import HANDLERS, main

CASES = [(command, handler) for command, handlers in HANDLERS.items() for handler in handlers]


@pytest.mark.parametrize("command,handler", CASES)
def test_registered_handler_help(command, handler):
    with pytest.raises(SystemExit) as exc:
        main([command, handler, "--help"])
    assert exc.value.code == 0


@pytest.mark.parametrize(
    "name", ["analyze_dexwm_canonical_helpers", "analyze_vjepa2_downstream_helpers"]
)
def test_analysis_helpers_import(name):
    assert importlib.import_module("wm_candidate_selection.cli." + name)
