#!/bin/sh
# Install only this package and its declared extras; no upstream cloning.
set -eu
python3 -m pip install -e ".${1:-[dev]}"
