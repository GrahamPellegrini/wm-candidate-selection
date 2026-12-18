import sys

import pytest

from wm_candidate_selection.world_model.training import (
    base_manifest,
    create_training_workspace,
    run_logged_subprocess,
)


def test_workspace_and_logged_cpu_subprocess(tmp_path):
    workspace = create_training_workspace(output_root=tmp_path, split_name="train", run_name="tiny")
    with pytest.raises(FileExistsError):
        create_training_workspace(output_root=tmp_path, split_name="train", run_name="tiny")
    manifest = base_manifest(
        schema_version="test.v1",
        split_name="train",
        run_name="tiny",
        run_dir=workspace.run_dir,
        repo_dirs={"missing": tmp_path / "absent"},
    )
    assert manifest["missing_rev"] is None
    assert manifest["missing_dirty"] is None
    log = workspace.run_dir / "cpu.log"
    run_logged_subprocess([sys.executable, "-c", "print('cpu child passed')"], log_path=log)
    assert "cpu child passed" in log.read_text()
