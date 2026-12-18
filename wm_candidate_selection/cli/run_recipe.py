"""Prepare or execute one named historical EgoDex recipe with explicit artifact pins."""

import argparse
import json
import string
import subprocess
import sys
from pathlib import Path


def build_command(recipe, values):
    """Expand whole scalar placeholders into argv, never into shell text."""
    command = []
    for token in recipe["command"]:
        fields = [name for _, name, _, _ in string.Formatter().parse(token) if name]
        if fields:
            if len(fields) != 1 or token != "{" + fields[0] + "}":
                raise ValueError("Recipe placeholders must occupy a whole argument")
            value = values[fields[0]]
            if (
                not isinstance(value, (str, int, float))
                or isinstance(value, bool)
                or str(value) == ""
            ):
                raise ValueError(f"Expected a nonempty scalar pin: {fields[0]}")
            command.append(str(value))
        else:
            command.append(token)
    prefix = [sys.executable, "-m", "wm_candidate_selection"]
    if recipe.get("launcher_processes", 1) > 1:
        prefix = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node",
            str(recipe["launcher_processes"]),
            "--module",
            "wm_candidate_selection",
        ]
    return prefix + command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--benchmark-config", type=Path, default=Path("config/benchmark.yaml"))
    parser.add_argument("--inputs-json", type=Path, required=True)
    parser.add_argument(
        "--execute", action="store_true", help="Execute; default prints the command plan"
    )
    args = parser.parse_args()
    import yaml

    recipe = yaml.safe_load(args.benchmark_config.read_text())["recipes"][args.name]
    values = json.loads(args.inputs_json.read_text())
    command = build_command(recipe, values)
    print(
        json.dumps(
            {
                "recipe": args.name,
                "command": command,
                "protocol": recipe,
                "actual_consumed_items": None,
            },
            indent=2,
        ),
        flush=True,
    )
    if args.execute:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
