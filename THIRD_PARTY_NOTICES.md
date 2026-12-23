# Third-party notices

Graham Pellegrini's original data/index utilities, policy wrappers, diffusion
implementation, action head, scoring adapters, training-action prior, validators,
reporting and tests are covered by this repository's MIT licence. No upstream
repository, pretrained weights or dataset is bundled. Interface compatibility
does not relicense upstream code or assets. Installed dependencies retain their
own licences; optional extras are dependency groups, not model installers.

| External component | Source and licence | Version or revision |
|---|---|---|
| EgoDex | [Official data and terms](https://github.com/apple-aiml-research/ml-egodex); separate dataset terms | Acquired by user; no archive hashes shipped |
| ACT runtime | [LeRobot](https://github.com/huggingface/lerobot), Apache-2.0 | 0.4.4 |
| V-JEPA2 | [Upstream](https://github.com/facebookresearch/vjepa2), MIT code; configured model weights CC-BY-NC-4.0 | `main`, not immutable; loader does not enforce `hub_ref` |
| DexWM | [Upstream](https://github.com/facebookresearch/dexwm), CC-BY-NC-4.0 code and weights | No upstream revision pinned in this release |
| SMPL-X | [Upstream terms](https://smpl-x.is.tue.mpg.de/), separate noncommercial research licence | Separately acquired if required |
| LeWM | [le-wm](https://github.com/lucas-maes/le-wm), MIT | `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac` |
| LeWM runtime | [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel), MIT | `21446f1ede6d5284e981bd7b47f432b994e6d812` |
| LeWM pretraining | [stable-pretraining](https://github.com/galilai-group/stable-pretraining), MIT | `e10d4279c607b8068f7fcf08946e61117e1880a6` |
| Tensor runtime | PyTorch and torchvision, BSD-style licences | Tested CPU versions in requirements-frozen.txt |

LeWM installation pins are recorded in `config/models.yaml`; they are not claims
about historical experiment revisions. Keep upstream notices in their checkouts.
The DexWM adapter expects an external compatibility patch; it is not distributed
in this part of the release. Legacy pickle names and external patch markers are
functional compatibility identifiers. Native DexWM scoring and the candidate-blind
pooled-latent diagnostic are different paths; the diagnostic is not evidence of
native prediction. The training-action prior is original fixed-statistics code,
not a LeWM rollout or upstream model implementation.
