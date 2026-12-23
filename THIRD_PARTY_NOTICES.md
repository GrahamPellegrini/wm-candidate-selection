# Third-party notices

Graham Pellegrini's original data/index utilities, policy wrappers, diffusion
implementation, action head, scoring adapters, training-action prior, validators,
reporting and tests are covered by this repository's MIT licence. One attributed DexWM patch is
distributed below; no full upstream repository, pretrained weights or dataset is bundled. Interface compatibility
does not relicense upstream code or assets. Installed dependencies retain their
own licences; optional extras are dependency groups, not model installers.

## V-JEPA2 publication installation pin

Both Hub calls use facebookresearch/vjepa2 commit
`204698b45b3712590f06245fbfba32d3be539812`, selected from upstream for installation.
The historical thesis code revision is unknown: retained manifests and registry
record only `main`. No trusted historical weight SHA-256 was preserved; cached
weight hashes are recorded at runtime and optional expected hashes are enforced.
This is not a claim that the pinned installation reproduces thesis training.
V-JEPA2 upstream code retains its MIT license; model assets retain their separate
noncommercial terms. This repository distributes neither code nor weights from it.

| External component | Source and licence | Version or revision |
|---|---|---|
| EgoDex | [Official data and terms](https://github.com/apple-aiml-research/ml-egodex); separate dataset terms | Acquired by user; no archive hashes shipped |
| ACT runtime | [LeRobot](https://github.com/huggingface/lerobot), Apache-2.0 | 0.4.4 |
| V-JEPA2 | [Upstream](https://github.com/facebookresearch/vjepa2), MIT code; configured model weights CC-BY-NC-4.0 | `204698b45b3712590f06245fbfba32d3be539812` (installation pin, not thesis revision) |
| DexWM | [Upstream](https://github.com/facebookresearch/dexwm), CC-BY-NC-4.0 code and weights | `74ccc30a3f390d49445b63ec6f7469805d5bd954`; attributed patch below |
| SMPL-X | [Upstream terms](https://smpl-x.is.tue.mpg.de/), separate noncommercial research licence | Separately acquired if required |
| LeWM | [le-wm](https://github.com/lucas-maes/le-wm), MIT | `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac` |
| LeWM runtime | [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel), MIT | `21446f1ede6d5284e981bd7b47f432b994e6d812` |
| LeWM pretraining | [stable-pretraining](https://github.com/galilai-group/stable-pretraining), MIT | `e10d4279c607b8068f7fcf08946e61117e1880a6` |
| Tensor runtime | PyTorch and torchvision, BSD-style licences | Tested CPU versions in requirements-frozen.txt |

LeWM installation pins are recorded in `config/models.yaml`; they are not claims
about historical experiment revisions. Keep upstream notices in their checkouts.
The DexWM adapter expects the compatibility patch distributed below. Legacy pickle names and external patch markers are
functional compatibility identifiers. Native DexWM scoring and the candidate-blind
pooled-latent diagnostic are different paths; the diagnostic is not evidence of
native prediction. The training-action prior is original fixed-statistics code,
not a LeWM rollout or upstream model implementation.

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
