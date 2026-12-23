# World-model candidate selection

EgoDex benchmark code for selecting policy action candidates with world models.
The package includes data indexing, policy/model training wrappers, frozen pools,
causal evaluation checks, motion baselines and numerical reporting.

## Setup

Use Python 3.10 or newer in a separate environment. Install only the model groups
you need. Acquire EgoDex separately under its dataset terms; no data, weights or
upstream model source is bundled.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev,data,policy,evaluation]'
python scripts/run.py --help
wm-candidate-selection --version
```

The console command, `python -m wm_candidate_selection` and `python scripts/run.py`
use the same dispatcher. Each invocation performs one bounded operation and exits.
Use `<command> <handler> --help` for the retained options; some older handlers use
underscores in their option names.

| Command | Main handlers |
|---|---|
| `index` | `windows`, `vjepa2`, `curriculum`, `validation`, `lewm-diagnostic` |
| `extract` | `dexwm`, `dexwm-bank`, `lewm`, `wrist`, `slices`, `action-stats`, support banks |
| `train` | `act`, `diffusion`, `vjepa2-action-head`, `vjepa2-no-ac`, `action-degradation`, `lewm`, `dexwm`, `recipe` |
| `freeze` | `policy` |
| `evaluate` | `act`, `guard`, `generic`, `lewm`, `dexwm`, `training-action-prior`, `baselines`, `compare`, `oracle` |
| `validate` | `candidates`, `evaluation`, `dexwm`, `dexwm-checkpoint`, `lewm-diagnostic`, `result` |
| `summarize` | `runs`, `causal`, `dexwm`, `curriculum`, `downstream`, `convergence` |
| `rank` | `windows` |
| `converge` | `plan`, `train`, `result` |

Optional groups are `data`, `data-training`, `policy`, `vjepa2`, `lewm`, `dexwm`,
and `evaluation`. External repositories and weight/revision pins are described
in `config/models.yaml` and `THIRD_PARTY_NOTICES.md`. The upstream licenses still
apply when original wrapper code is MIT licensed.

Choose roots in `config/paths.example.env` or pass explicit paths. Relative paths
in `BenchmarkPaths.from_config(path)` resolve beside that YAML file. For installed
wheels, keep the configuration files and set `PROJECT_ROOT` to the directory that
contains `config/benchmark.yaml`; convergence reads its schedule there. Use only
trusted pickle indices and checkpoints, since their loaders can execute Python.

## Minimal EgoDex path

Run from the checkout. Choose your local dataset and output roots below. The raw
layout is `<split>/<task>/<episode>.hdf5` with a paired `.mp4`. Train and test
must contain separate episodes. This is a runnable recipe, not evidence that a
native training run or its upstream environment was validated by the CPU tests.

```sh
export DATA_ROOT="$PWD/data"
export OUTPUT_ROOT="$PWD/runs"
export PROJECT_ROOT="$PWD"
TRAIN_RAW="$DATA_ROOT/egodex/raw/train_part1"
TEST_RAW="$DATA_ROOT/egodex/raw/test"
TRAIN_INDEX="$OUTPUT_ROOT/index/train_part1"
TEST_INDEX="$OUTPUT_ROOT/index/test"

python scripts/run.py index windows --data-dir "$TRAIN_RAW" --output-dir "$TRAIN_INDEX"
python scripts/run.py index windows --data-dir "$TEST_RAW" --output-dir "$TEST_INDEX"
TRAIN_WINDOWS="$TRAIN_INDEX/windows_obs16_pred16_s128.pkl"
TEST_WINDOWS="$TEST_INDEX/windows_obs16_pred16_s128.pkl"

python scripts/run.py train act --split train_part1 --windows-pkl "$TRAIN_WINDOWS" \
  --output-root "$OUTPUT_ROOT/act-training" --epochs 1 --max-train-batches 15 --seed 42
```

Choose the exact checkpoint produced by that command. Set `ACT_CHECKPOINT` to its
path. No command searches for the latest checkpoint in the examples below.

```sh
python scripts/run.py freeze policy --policy act --checkpoint-path "$ACT_CHECKPOINT" \
  --split test --windows-pkl "$TEST_WINDOWS" --output-root "$OUTPUT_ROOT/frozen" \
  --num-policy-candidates 5 --eval-ratio 0 --seed 42
```

Set `FROZEN_RUN` to the exact directory printed by the freeze command. Keep its
manifest and `candidates.jsonl` together. The same file must be reused by B2/B3.

```sh
python scripts/run.py validate candidates --candidate-run-dir "$FROZEN_RUN" \
  --family act_policy --expected-windows "$TEST_WINDOW_COUNT" --seed 42
python scripts/run.py evaluate baselines --windows-pkl "$TEST_WINDOWS" \
  --output-dir "$OUTPUT_ROOT/baselines"
```

`TEST_WINDOW_COUNT` is the count printed by indexing, not a fixed dataset-wide
constant. For diffusion pools, use `--policy diffusion_transformer`, the matching
checkpoint and `--family diffusion_policy`. Diffusion noise is keyed by seed,
window ID and candidate index; changing batch size or K preserves existing draws.

For V-JEPA2 + action head, install `.[vjepa2]`. Build explicit lean training/test
extractions, train on the training extraction, then score the frozen test pool:

```sh
python scripts/run.py index vjepa2 --split_name train_part1 --windows_pkl "$TRAIN_WINDOWS" \
  --conditioning_mode lean --full --world_model_root "$OUTPUT_ROOT/vjepa2"
python scripts/run.py index vjepa2 --split_name test --windows_pkl "$TEST_WINDOWS" \
  --conditioning_mode lean --full --world_model_root "$OUTPUT_ROOT/vjepa2"
python scripts/run.py train vjepa2-action-head --split_name train_part1 \
  --world_model_dir "$TRAIN_EMBEDDINGS" --windows_pkl "$TRAIN_WINDOWS" \
  --output_root "$OUTPUT_ROOT/action-head" --epochs 1 --max_pairs 896
python scripts/run.py evaluate guard --split test --checkpoint-path "$ACT_CHECKPOINT" \
  --windows-pkl "$TEST_WINDOWS" \
  --world-model-dir "$TEST_EMBEDDINGS" --adapter-json "$ACTION_HEAD_ADAPTER" \
  --support-world-model-dir "$TRAIN_EMBEDDINGS" --support-windows-pkl "$TRAIN_WINDOWS" \
  --candidate-source policy_frozen --frozen-policy-candidates-run-dir "$FROZEN_RUN" \
  --require-explicit-artifacts --goal-source none --goal-weight 0 --retrieval-scope global \
  --selection-mode best_score --output-root "$OUTPUT_ROOT/b2"
```

Set `TRAIN_EMBEDDINGS`, `TEST_EMBEDDINGS` and `ACTION_HEAD_ADAPTER` to the explicit
artifacts printed by extraction/training. Pin backbone revisions/weights in the
model configuration before execution. For B3 change selection mode to
`world_model_only`, set `--policy-deviation-weight 0`, and choose another output
root. B3 defaults to excluding policy candidate 0. Validate each resulting run:

```sh
python scripts/run.py validate evaluation --candidate-run-dir "$FROZEN_RUN" \
  --guard-run-dir "$B2_RUN" --branch b2 --expected-candidate-source policy_frozen \
  --expected-windows "$TEST_WINDOW_COUNT" --output-json "$B2_RUN/fair_validation.json"
```

Repeat with `B3_RUN` and `--branch b3`. The validator checks hashes, causal claims,
training-only support, zero episode overlap, source order, eligibility and window
coverage. Generic DexWM wrist scoring is rejected; use native `evaluate dexwm`
with its patch-token/full-pose artifacts and explicit training support instead.

## Branches, model names and units

- B1 selects the policy baseline at candidate index 0 from the saved pool.
- B2 selects the highest score among all K candidates, including index 0.
- B3 selects among indices 1 through K-1 and uses no policy-deviation penalty.
  The shared low-level eligibility API retains its historical default; the
  public runner makes exclusion explicit. Any all-candidate ablation must be labelled.
- A pool has a consistent, explicit K. Ranking requires K >= 2. B3 requires a
  nonempty eligible set. Pool source, SHA-256, seed and episode identity travel
  with evaluation artifacts.
- Names are V-JEPA2 + action head, V-JEPA2 no-AC, action-degradation control,
  LeWM rollout, DexWM, and training-action prior. The internal `pointworld` package
  is the action-degradation control, not a trained native PointWorld model.
- `translation_l2` is the historical translation RMSE per axis, equal to Euclidean
  translation distance divided by sqrt(3). `translation_euclidean_m` is distance
  in metres. Rotation metrics are degrees with the retained acos clamp. Normalized
  policy losses and each model's convergence loss have their own units and cannot
  be pooled as physical position errors.
- Historical LeWM terminal-image scoring is oracle conditioned. Causal LeWM uses
  history only and training-only normalization/support. Reports retain this distinction.

The training-action prior uses fixed training delta statistics with no learned
weights. `extract action-stats` builds them; `evaluate training-action-prior`
scores a frozen pool. Expected episode/row counts are explicit audit gates.
`extract cache` exposes the historical cache helper; unimplemented extraction
routes raise `NotImplementedError`. Use the implemented family-specific extractors.

## Numerical reporting and ranking

Create a JSON file mapping branch names to exact run directories:
`{"branch_runs":{"b1":"/chosen/run1","b2":"/chosen/run2"},"pairwise_runs":{}}`.
Paths may be relative to that JSON file. Summaries preserve missing values as null
and retain saved metric-unit metadata.

```sh
python scripts/run.py summarize runs --runs-json run-pins.json --output-dir report
python scripts/run.py rank windows --runs-json seed-pins.json --score-direction higher \
  --bootstrap-samples 10000 --output report/ranking.json
```

`seed-pins.json` maps fixed seed labels to saved B2/B3 runs. Use `higher` for
higher-is-better guard scores and `lower` for costs. Positive Spearman always means
better ranking. Ties use average ranks; constant/nonfinite windows are undefined.
The bootstrap resamples whole physical episodes jointly across seeds. The audit
recomputes candidate errors and verifies the saved selected action/error.

Baseline `--references-json` accepts aligned per-window errors for all six
`act_seed42/43/44` and `dp_seed42/43/44` references plus ordered `window_ids`.
It pools seed errors before computing relative changes, including ACT seed42.

## Exposure convergence and historical recipes

```sh
python scripts/run.py converge plan --output plans.json
python scripts/run.py converge train --model act --size 1k --inputs-json inputs.json \
  --output-dir runs/convergence/act/1k --prepare-only
```

For ACT/DP, `inputs.json` supplies `windows_pkl`. V-JEPA2/control also requires
`world_model_dir`. LeWM supplies `lewm_config` with the explicit upstream paths,
export and action dimension described by `LeWMTrainingConfig`. DexWM supplies
`repo_dir`, `egodex_train_dir`, `extracted_train_dir`, `feature_window_count`,
`frames_dir` and `selection_sha256`; execution performs full feature validation.
Remove `--prepare-only` to execute one cell. This does not mark a cell completed.
After training, `converge result` requires its exact `--manifest-path`; then use
`validate result` and `summarize convergence` to read validated cells.

The six sizes are 1k, 5k, 10k, 25k, 50k, 100k across seven families. The default
planner emits these 42 cells; `all` is an explicit optional entry. Exposure is
optimizer steps times global batch, in each family's data unit. Planned item
opportunities are distinct from measured consumption. No-AC/control can have
fewer distinct available pairs than the requested cap. DexWM uses four processes
at 50k/100k and two below. DexWM has seed42 only. LeWM seed43/44 are repeat labels;
`--device cpu` records one execution process while retaining historical planned
world size two. Actual consumed items remain unknown until measured.

`train recipe --name NAME --inputs-json pins.json` prints a named historical
command from `config/benchmark.yaml`; add `--execute` to run it. Progressive DexWM
uses explicit parent checkpoints and resets training state at stages 2/3 (150,000
planned opportunities/stage). Independent fixed100k has no parent and requires
its protocol/validation pins. The historical diffusion rerun uses three processes
and 100,032 planned opportunities. Native DexWM training support and the 18 paired
comparisons retain separate names. These historical routes do not redefine the
canonical causal protocol. The audited simulated DexWM trainer was dropped
because it contained no model or optimizer.

## Verification

```sh
ruff check .
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -m pytest -q
python -m build
```

Tests exercise synthetic indices, real small optimizer updates where applicable,
argument forwarding, frozen-pool contracts and numerical checks on CPU. They do
not establish native GPU training, a complete dataset run or numerical thesis
reproduction. See `CONTRIBUTING.md` and `THIRD_PARTY_NOTICES.md` for contribution
and dependency boundaries.

## Table 6.1 B1 regression

The default check validates the published values and source-hash structure in
`references/b1_table_6_1.json` against Table 6.1. It runs on CPU and requires
no external artifacts. This checks a frozen summary, not reaggregation of
private decisions. The optional saved-decision replay needs only the base
package and test tools, and loads no model, checkpoint, HDF5 or pickle:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q -s tests/test_b1_regression.py
# With the external frozen-input reference configured:
export B1_REGRESSION_REFERENCE=/chosen/reference.json
python -m pytest -q -s tests/test_b1_regression.py
```

The tiny fixture and published-summary check always run. A nonempty
`B1_REGRESSION_REFERENCE` switches to full external replay: configured missing
files, bad hashes, incomplete windows or differing candidate-0 chunks fail.
Expected means (DP 0.1170 m / 40.01 degrees; ACT 0.0647 m / 22.38 degrees) and 95% intervals
are the printed values in Table 6.1, `tab:branch1_baseline`, from the corrected
thesis. Each comparison prints its unrounded value and absolute difference.
Means must match at four decimal places for translation and two for rotation. Interval
endpoints allow an absolute difference of 0.05 in table units (metres or degrees),
as approved for the known bootstrap-RNG difference: the DP rotation upper bound
replays as 40.396584682524 degrees versus the printed 40.42 degrees. This interval
tolerance does not relax the mean checks.
Translation is the historical RMS-per-axis convention; rotation is degrees.
All windows across seeds 42/43/44 contribute to the mean. Intervals use 2,000
draws resampling seeds, then episodes within each sampled seed, with random seed
20260907. Episode order follows first appearance in the saved decisions.

Keep the full replay reference and research artifacts outside this repository.
Only small values/hashes are distributed in `references/`; see its README for
other archived table summaries and their limits. The external replay reference
schema is `{"test_index": FILE, "policies": {"DP": SEEDS, "ACT": SEEDS}}`.
`FILE` is `{"path": "relative/or/absolute/path", "sha256": "64 hex digits"}`;
relative paths resolve beside the reference JSON. `SEEDS` has exactly the keys
`"42"`, `"43"`, `"44"`, each containing:

```json
{
  "manifest": {"path": "run/manifest.json", "sha256": "..."},
  "decisions": {"path": "run/decisions.jsonl", "sha256": "..."},
  "candidates": {"path": "run/candidates.jsonl", "sha256": "..."},
  "n_windows": 7607,
  "n_episodes": 3229,
  "window_ids_sha256": "..."
}
```

The window digest hashes sorted window IDs, UTF-8 encoded, each followed by a
newline. Pin hashes from reviewed frozen artifacts before running the test;
do not refresh them to silence failures. Use corrected ACT seed 42, plus the
original seed 43/44 policy runs. The replay verifies pool hashes against both
the external reference and each run manifest, and checks all six window sets
agree. It aggregates `act_immediate_translation_l2` and
`act_immediate_rotation_deg_mean` from decisions, after verifying the saved
`act_action_chunk` equals pool candidate 0. This validates frozen-error
aggregation and provenance, not recomputation of errors from raw target poses,
training, or the origin of artifacts before they were pinned. The test index is
hash-checked without deserializing it.
