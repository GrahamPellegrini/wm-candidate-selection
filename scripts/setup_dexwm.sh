#!/usr/bin/env bash
# Install the attributed CC-BY-NC-4.0 patch into a NEW checkout.
set -euo pipefail
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
revision=74ccc30a3f390d49445b63ec6f7469805d5bd954
destination=${1:?Usage: scripts/setup_dexwm.sh NEW_CHECKOUT_DIRECTORY}
if [[ -e "$destination" ]]; then
    echo "Refusing to overwrite existing destination: $destination" >&2
    exit 1
fi
git clone https://github.com/facebookresearch/dexwm.git "$destination"
git -C "$destination" checkout --detach "$revision"
git -C "$destination" apply --check "$repo_root/patches/dexwm/extracted-training.patch"
git -C "$destination" apply "$repo_root/patches/dexwm/extracted-training.patch"
PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" python - "$destination" <<'PY'
import sys
from pathlib import Path
from wm_candidate_selection.world_model.dexwm.training import _assert_convergence_patch
_assert_convergence_patch(Path(sys.argv[1]))
print("DexWM convergence marker checker: 0 missing")
PY
printf 'DexWM upstream revision: %s\n' "$revision"
