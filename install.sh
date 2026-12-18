#!/bin/sh
# Optional external sources live in a caller-selected directory, outside this repo.
set -eu
if [ "${1:-}" = "--lewm" ]; then
    : "${2:?Usage: ./install.sh --lewm /chosen/upstream/root}"
    python3 - "$2" <<'PY'
import pathlib
import subprocess
import sys

import yaml

root = pathlib.Path(sys.argv[1]).expanduser().resolve()
settings = yaml.safe_load(pathlib.Path("config/models.yaml").read_text())
for repo in settings["lewm_training_upstreams"]:
    destination = root / repo["name"]
    if destination.exists():
        revision = subprocess.check_output(
            ["git", "-C", str(destination), "rev-parse", "HEAD"], text=True,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(destination), "status", "--porcelain"], text=True,
        ).strip()
        if revision != repo["revision"] or dirty:
            raise SystemExit(f"Refusing to alter existing checkout: {destination}")
    else:
        subprocess.run(["git", "clone", repo["url"], str(destination)], check=True)
        subprocess.run(["git", "-C", str(destination), "checkout", "--detach", repo["revision"]],
                       check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-e", str(destination)], check=True)
PY
else
    python3 -m pip install -e ".${1:-[dev]}"
fi
