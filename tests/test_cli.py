"""Exercise the installed public interface on CPU without model extras."""

import subprocess
import sys
from importlib.metadata import version

import pytest


@pytest.mark.parametrize(
    "command",
    [["wm-candidate-selection"], [sys.executable, "-m", "wm_candidate_selection"]],
)
def test_installed_help(command, tmp_path):
    result = subprocess.run([*command, "--help"], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "EgoDex" in result.stdout
    assert "not yet ported" in result.stdout


def test_installed_version(tmp_path):
    result = subprocess.run(
        ["wm-candidate-selection", "--version"], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == version("wm-candidate-selection")


def test_unknown_command_fails(tmp_path):
    result = subprocess.run(
        ["wm-candidate-selection", "train"], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "unrecognized arguments" in result.stderr
