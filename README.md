# World-model candidate selection

Original code: [MIT](LICENSE). Separately acquired **V-JEPA2 and DexWM weights
have CC-BY-NC-4.0 restrictions**; DexWM code is also noncommercial. EgoDex and
SMPL-X have separate terms. See [third-party notices](THIRD_PARTY_NOTICES.md).

Can a world model choose a better hand motion than a policy's first suggestion?
A policy proposes several action chunks; a world model scores them; a selector
picks one. For example, from five proposed wrist trajectories, candidate 3 might
score highest. **B1** keeps candidate 0 (the policy baseline), **B2** chooses among
all candidates, and **B3** excludes candidate 0 and the policy-deviation penalty.
Candidates and test windows stay fixed across comparisons.

Companion code for Graham Pellegrini's *Learning to Select Actions for Complex
Hand Tasks: A Comparative Study of Visuomotor Policies and Latent World Models*
(MSc Artificial Intelligence, University of Malta, 2026).
[Thesis page](https://grahampellegrini.github.io/online-dossier/masters/).
This release provides experiment wrappers and CPU checks; it does not distribute
the thesis checkpoints, saved runs or complete numerical reproduction inputs.

## Install and verify on CPU

From the cloned checkout, with Python 3.10 or later (tested locally on 3.12.3):

```sh
git clone https://github.com/GrahamPellegrini/wm-candidate-selection.git
cd wm-candidate-selection
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev,data]'
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
ruff check .
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -m pytest -q
bash scripts/smoke.sh
python -m build
```

This is the CI dependency recipe. [requirements-frozen.txt](requirements-frozen.txt)
records the exact tested CPU environment, not the historical GPU training environment.
To recreate it, install `-r requirements-frozen.txt` then `-e '.[dev,data]'`.
The smoke command uses synthetic fixtures: one paired episode, one window,
index and baseline artifacts, and near-zero constant-velocity error. It needs no
EgoDex, weights or GPU and downloads nothing after installation. Tests also cover
frozen-pool selection and reporting. They do not prove native training works.

## Data: EgoDex

Obtain the dataset from the [official EgoDex release](https://github.com/apple-aiml-research/ml-egodex)
and read its linked licence and dataset terms before downloading. The official
archives are about 300 GB per training part and 16 GB for test. Allow space for
both archives and extracted files, plus model caches and generated features.
Download `part1.zip`, `part2.zip`, `part3.zip` and `test.zip` from that page;
extract each separately. Part 1 alone is enough for the first recipe.

The index command expects `<split>/<task>/<episode>.hdf5` and a matching `.mp4`.
Point it at the extracted `part1` directory (called `train_part1` in experiments):

```sh
python scripts/run.py index windows --data-dir /path/to/part1 --output-dir runs/index/train_part1
python scripts/run.py index windows --data-dir /path/to/test --output-dir runs/index/test
```

Replace `/path/to/...` with your extracted directories. For cumulative splits,
combine parts 1+2 and 1+2+3 while preserving unique task/episode pairs; detect
filename collisions rather than overwriting episodes. No merge manifest is
released, so verify your assembled index against these thesis Table 4.1 counts:

| Split | Episodes | Windows |
|---|---:|---:|
| train_part1 | 46,091 | 140,239 |
| train_part1_2 | 140,654 | 291,369 |
| train_part1_2_3 | 194,333 | 430,962 |
| test | 3,229 | 7,607 |

Windows use 16 observed frames, 16 predicted frames, stride 128; paired HDF5
transforms include `transforms/leftHand` and `transforms/rightHand` (N x 4 x 4).
Native extractors also require camera/joint transforms and actual video frames.
`inventory.csv`, `episode_lengths.json` and the printed window count audit the
local index. Never use held-out test episodes for training or support retrieval.
Only load trusted pickle indices and checkpoints.

## Models and running experiments

Use `python scripts/run.py --help`, then e.g. `train act --help` for options.
Hyphenated and underscore spellings of legacy options are accepted.
The console entry point `wm-candidate-selection` uses the same dispatcher.
[Training recipes](docs/training_recipes.md) describe explicit artifact paths,
B1/B2/B3 evaluation, metric units, component-specific seeds and convergence schedules.
Optional extras: `policy` (ACT/DP, LeRobot 0.4.4), `vjepa2`, `lewm`, `dexwm`,
`evaluation`. Install only what you run; these are not verified GPU environment locks.
Names used here: V-JEPA2 + action head, LeWM rollout, DexWM, training-action prior,
and action-degradation control (internal package `pointworld`).

[V-JEPA2 checkpoints](https://github.com/facebookresearch/vjepa2#models) and
[DexWM setup/weights](https://github.com/facebookresearch/dexwm) are external.
[LeWM](https://github.com/lucas-maes/le-wm) installation commits are pinned in
[config/models.yaml](config/models.yaml); LeRobot is version pinned.
V-JEPA2 enforces an immutable installation revision for encoder/preprocessor
code; see the installation note below. No trusted historical backbone weight hashes or
thesis-trained checkpoints are released. Native DexWM training requires the attributed patch shipped in
`patches/dexwm/`; run `bash scripts/setup_dexwm.sh NEW_DIRECTORY` to clone the
pinned upstream base, apply it and check all required training markers.
Legacy pickle prefixes and the external `wact_extracted_dispatch` marker are
retained only for compatibility, not as project names.

## Reproduction status

Training seeds and saved run labels are distinct:

| Component | Actual training seeds | Saved labels / scope |
|---|---|---|
| DP and ACT policies | 42, 43, 44 | 42, 43, 44 |
| V-JEPA2 family | 42, 43, 44 | Controls reuse the corresponding action head |
| LeWM world model | 3072, 43, 44 | The checkpoint labelled 42 was trained with seed 3072 |
| DexWM | Single-seed | Consult the recipe; convergence label 42, fixed-budget global seed 0 |

Pooled bootstrap intervals use 2,000 draws with RNG seed **20260907**:
resample seed labels first, then task/episode clusters within each sampled seed,
retaining all windows in each sampled episode. This is separate from model
training seeds. The [B1 replay](wm_candidate_selection/evaluation/b1_regression.py)
uses that RNG seed by default; see [training recipes](docs/training_recipes.md)
for the replay inputs and the separate ranking-bootstrap protocol.

[The complete table/figure matrix](docs/reproduction.md) maps the corrected
thesis to commands, prerequisites and missing artifacts. The CPU smoke is fully
reproducible here; thesis numerical results are only partly supported or unavailable.
Table 6.1's default check validates the published summary and source-hash
structure in `references/b1_table_6_1.json` (DP 0.1170 m / 40.01 degrees;
ACT 0.0647 m / 22.38 degrees). Run
`python -m pytest -q -s tests/test_b1_regression.py` on CPU with no external data.
Set `B1_REGRESSION_REFERENCE=/chosen/reference.json` for full hash-checked
artifact replay; all six frozen runs are then required. No artifact download
is currently provided. Summary validation does not recompute private errors.
[Reference scope and other table values](references/README.md) lists the available
values/CIs/hashes and separates archived report versions from final-table claims.

CPU checks take seconds after installation; allow several GB for the environment.
Thesis Table 5.1 reports L40S GPUs: ACT/DP used four, V-JEPA2 extraction two
(about 2.2 hours on the largest split), action-head training one (about 12 seconds).
DexWM training across three splits took about 150 hours on three to four GPUs;
LeWM about 15 minutes. These are historical measurements, not smoke requirements
or promises for other hardware. Feature/cache disk sizes were not recorded here.

## Citation and contact

```bibtex
@mastersthesis{pellegrini2026selection,
  author = {Graham Pellegrini},
  title = {Learning to Select Actions for Complex Hand Tasks: A Comparative Study of Visuomotor Policies and Latent World Models},
  school = {University of Malta},
  year = {2026},
  url = {https://grahampellegrini.github.io/online-dossier/masters/}
}
```

Machine-readable citation: [CITATION.cff](CITATION.cff).
Questions and contributions: [GitHub Issues](https://github.com/GrahamPellegrini/wm-candidate-selection/issues)
and [CONTRIBUTING.md](CONTRIBUTING.md).

### V-JEPA2 installation revision

Both the encoder and preprocessor load Hub code at
`204698b45b3712590f06245fbfba32d3be539812`. This is an installation pin selected
for publication, **not** the thesis revision: historical extraction manifests
and the retained model registry record only `main`. PyTorch Hub expresses the
pin as `facebookresearch/vjepa2:COMMIT`. Mutable revisions are rejected.
Successful extraction metadata records the loaded commit and the SHA-256 of
cached `vitl.pt` / `vitg.pt` when present. No trusted historical weight hash was
found; an optional registry `weight_sha256` enforces a supplied expected hash,
including rejecting a corrupt cache before model loading. Stub results report
no loaded revision.

This upstream commit sets its weight download base to `http://localhost:8300`
in `src/hub/backbones.py`. Native execution therefore requires the separately
acquired official weights already in the PyTorch Hub checkpoint cache (or an
upstream-compatible local weight server). The mocked CPU tests check revision
forwarding and hash enforcement; they do not validate native downloads or
establish historical numerical equivalence.
