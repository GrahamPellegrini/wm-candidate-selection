# Third-party notices

This scaffold contains original package and repository setup code. It vendors no
upstream code, weights or datasets. The MIT license covers original code only;
installed dependencies keep their own licenses.

Before importing code, record its source, immutable revision, license and required
notices here. External model revisions and weight locations belong in
`config/models.yaml` after validation. Optional extras are dependency groups,
not model installers or verified complete training environments.

EgoDex data must be acquired separately under its own terms. DexWM upstream code
is subject to CC-BY-NC-4.0, and SMPL-X has separate noncommercial research terms;
neither is covered by this repository's MIT license. Optional upstream installation
and exact revision checks will be added with the model port.

## Data port provenance

Data and utility modules originate in Graham Pellegrini's original implementation
at source revision `8496263`. No dataset, model weights or upstream repository is
included. `data/wm_extraction.py` and `data/wm_dataset.py` reproduce DexWM's
EgoDex joint ordering, camera conventions and image preprocessing interface.
These interfaces must remain compatible with the separately acquired DexWM
implementation, which retains its CC-BY-NC-4.0 terms. This port does not relabel
upstream code or assets as MIT. External model execution and immutable upstream
revision validation belong to the subsequent model port.

## Policy port provenance

Policy wrappers, trainers, shared transforms, candidate planning and guard metrics
originate in the author's source revision `8496263`. The deterministic diffusion
noise and metric-unit fixes are selected from revision
`1b0cb7a298b0dade08e6b3dfcfcaec64edfef0ae`. The plotting-free run-loading and
episode-splitting helpers come from the same original implementation.

ACT delegates to the separately installed Hugging Face LeRobot package
(`lerobot==0.4.4`, Apache-2.0). The diffusion Transformer and DDIM scheduler are
original implementations of published methods, rather than vendored upstream
sources. PyTorch and torchvision remain separately installed dependencies under
their respective BSD-style licenses. No upstream implementation, pretrained
weights or dataset is included in this port.

Zero-motion and constant-velocity reference functions, pooled-seed summaries and
their regression tests are selected from the author's original revision
`7b819be608d237630adfb0ab841489563a51338b`. Historical result text and the
one-off report generator are excluded.

## DexWM adapter provenance

Checkpoint loading, native action scoring, support retrieval and sparse attention
adaptation originate in the author's source revision `8496263`. Training-only
support separation follows the approved fixes in `1b0cb7a298b0dade08e6b3dfcfcaec64edfef0ae`.
The external DexWM implementation, backbone and weights remain separately acquired
under their own terms. No upstream source or model assets are vendored here.
