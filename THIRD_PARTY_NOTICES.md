# Third-party notices

This repository contains original code and one attributed DexWM patch, described
below. It distributes no full upstream source tree, weights or datasets. The MIT
license covers original code only; the patch and installed dependencies retain
their own licenses. Statements below about unvendored upstream implementations
refer to full source trees, with the distributed patch as the stated exception.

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

## World-model training port provenance

The action-conditioned transition head, training pair loading, world-model I/O,
training workspace helpers, V-JEPA2 + action head trainer, DexWM artifact checks
and DexWM training wrapper originate in the author's source revision `8496263`.
The LeWM command builder is extracted from that revision's
`src/cli/lewm_train_pilot.py`, preserving its scientific overrides. Package imports,
manifest namespaces and display names use this repository's name. Historical
pickle names and required external DexWM patch markers remain compatibility
identifiers. The selected #45 branch does not change these training algorithms;
its DexWM trainer change only deduplicates an identical SHA-256 helper.

LeWM delegates to separately installed `lucas-maes/le-wm`,
`galilai-group/stable-worldmodel` and `galilai-group/stable-pretraining`, all MIT
licensed at the installation revisions recorded in `config/models.yaml`.
Their own license notices remain in their checkouts. These pins are not claims
about historical experiment provenance, and no upstream code or weights are
included here. DexWM retains the noncommercial terms described above.
## Shared scorer and training-action prior provenance

Shared numeric helpers, exact support lookup and the training statistics builder
are original code from revision `8496263`. Information-access declarations,
training/evaluation episode separation, flexible pool contracts, selection-rate
helpers and the prior evaluator use approved runner revision
`1b0cb7a298b0dade08e6b3dfcfcaec64edfef0ae`. The evaluator is renamed from
`evaluate_lewm_action_prior` to `evaluate_training_action_prior`, and its builder
from `build_lewm_action_stats` to `build_training_action_stats`. This fixed prior
has no learned weights and uses no LeWM rollout or upstream model code.

## Remaining world-model port provenance

The extraction loaders, output provenance, validation and curriculum helpers,
action-degradation and no-AC diagnostic runners, artifact guards, sweeps and
DexWM native evaluation originate in the author's revision `8496263`. The
historical DexWM wrapper and pooled-latent diagnostic remain separate from the
native runtime. The pooled diagnostic retains its candidate-blind source
calculation; it is not evidence of native prediction. Existing scorer and
support helpers are reused. Package names, display names, manifest namespaces
and configured roots follow this repository. Historical pickle identifiers are
retained only for reading old inputs. No upstream source or model assets are
included in this port.

Selected runner fixes in `1b0cb7a298b0dade08e6b3dfcfcaec64edfef0ae` additionally
supply flexible candidate counts, support separation, frame evidence, selection
rates and runner provenance in these ports. Thesis B3 defaults to excluding the
original policy candidate. This port does not copy the branch's handovers or
one-off reports.

## Distributed DexWM patch

`patches/dexwm/extracted-training.patch` contains modified excerpts of
[Meta's DexWM](https://github.com/facebookresearch/dexwm), copyright Meta
Platforms, Inc. and affiliates, licensed under
[CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/legalcode).
This patch is distributed under those terms, **not** the repository MIT license.
Retain upstream notices and attribution when applying or redistributing it.
Graham Pellegrini modified the extracted-feature training route, bounded training,
final-update persistence, distributed synchronization and loader timing.
The patch base is upstream `74ccc30a3f390d49445b63ec6f7469805d5bd954`;
the modified source revision is `d274aee0f301f2482d3b90aafacc42394702dc11`.
The latter includes local changes and must not be used as an upstream clone pin.
No other upstream source, weights or datasets are distributed.

Install into a new directory with `bash scripts/setup_dexwm.sh PATH` after
installing the base package, data dependencies and PyTorch. The command clones
and pins upstream, applies the patch and invokes the existing convergence marker
checker. It does not install DexWM's optional native runtime dependencies or
validate training numerics. The historical `wact_extracted_dispatch` marker is
retained for compatibility with the checker.
