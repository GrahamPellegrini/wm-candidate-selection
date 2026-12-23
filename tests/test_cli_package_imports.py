"""A globally installed research tree must not mask unported package imports."""

import ast
from pathlib import Path


def test_cli_imports_do_not_depend_on_source_tree_namespaces():
    forbidden = {
        "reporting",
        "data",
        "world_model",
        "policy",
        "utils",
        "cli",
        "convergence",
        "ope",
        "wact",  # Legacy package prefix must not be imported by public handlers.
    }
    for path in Path("wm_candidate_selection/cli").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                assert node.module.split(".")[0] not in forbidden, str(path)
            elif isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] not in forbidden for alias in node.names), str(
                    path
                )
