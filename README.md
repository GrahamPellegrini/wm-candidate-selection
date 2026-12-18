# World-model candidate selection

EgoDex benchmark code for selecting policy action candidates with world models.

This stage provides package setup only. Data, policy and model implementations
will arrive in later pull requests. The command currently offers help and version
information; it does not run experiments.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
wm-candidate-selection --help
python scripts/run.py --version
ruff check .
python -m pytest
```

Optional dependency groups are `data`, `policy`, `vjepa2`, `lewm` and `dexwm`.
These are starting dependency declarations, not validated model environments;
upstream code, pinned revisions and weights will be handled in the model stage.
Choose local roots using `config/paths.example.env`. Configuration files contain
placeholders until their protocol and model ports are validated.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development rules and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dependency boundaries.

## Data and portable roots

Install `pip install -e '.[data]'` for HDF5, video and numerical extraction
helpers. Dataset loaders additionally require `.[data-training]`. Indexing and
path helpers do not require model weights. `config/benchmark.yaml` carries the
retained observation, prediction, stride and training defaults; relative paths
resolve beside that YAML file through `BenchmarkPaths.from_config(...)`.
Environment overrides are listed in `config/paths.example.env`. Empty overrides
use the configured defaults. Relocating a trusted local pickle index requires
explicit source and destination roots through `SOURCE_DATA_ROOT`/`DATA_ROOT` or
`SOURCE_OUTPUT_ROOT`/`OUTPUT_ROOT`; there are no machine-specific path guesses.
Only load pickle indices you trust, since pickle can execute Python code.

The legacy `DataExtractor` placeholder routes raise `NotImplementedError`.
Use `run_wm_extraction` for implemented DexWM frame/features extraction. Its
feature route requires separately configured upstream code and weights. V-JEPA2
model delegates become executable with the later model port. Candidate counts,
candidate sources and branch eligibility remain for the later evaluation port.

### World-model training ports

The V-JEPA2 + action head trainer consumes extracted latent transition pairs;
its CPU test performs one real optimizer update. DexWM training is an external
process wrapper. Its CPU smoke test uses a miniature external trainer that takes
one optimizer step and writes a checkpoint; this does not validate the native
DexWM network or a GPU training environment. Native DexWM training additionally
requires the external convergence, extracted-feature and distributed-forward
patches checked by the wrapper. External patch marker names are compatibility
identifiers retained from the source implementation.

LeWM training needs the upstream install. In an isolated Python environment,
first run `./install.sh '[lewm]'`, then
`./install.sh --lewm /chosen/upstream/root`. The three source revisions are pinned
in `config/models.yaml`; these are installation pins selected for this port,
not asserted historical training revisions. No upstream source is vendored.
A complete native training run at these installation pins has not been validated.

`wm_candidate_selection.cli.lewm_train_pilot` exposes `LeWMTrainingConfig`,
`build_lewm_command` and `run_lewm_training`. Supply the three installed checkout
paths, an export directory, output root and exported action dimension. Preparation
is the default; `prepare_only=False` executes upstream training. The command
preserves linear learning-rate scaling from batch 128 at 5e-5, the positive
`max_steps` cap, and the 9999 epoch ceiling used when steps govern termination.
The CPU contract test checks the complete argument list and saved provenance.
It does not train a LeWM network. Actual execution records upstream revisions
and dirty state, accelerator and device count. Planned exposure and actual
consumed examples must be reported separately.
## Ranking audit

Install `pip install -e '.[evaluation]'` for the CPU ranking audit.
`wm_candidate_selection.evaluation.ranking.load_rows(run_dir, {}, {})` reads
saved manifests, decisions and complete candidate pools, recomputes translation
errors, and checks them against the saved selected action. Pass the returned
rows as `summarize({"42": rows})` for the mean and episode-clustered 95% interval.
Physical episodes stay together across fixed seeds in each bootstrap draw.

`window_correlations(scores, errors)` accepts aligned arrays of shape
`(windows, K)` with any fixed `K >= 2`. The default treats scores as costs;
pass `score_direction="higher"` to either ranking loader or correlation function
for higher-is-better scores. Positive correlation always means better ranking.
Ties use average ranks; constant or nonfinite rows are counted as undefined.
The saved-pool audit uses historical `translation_l2`, the translation error
divided by square root of three, in metres per axis. This positive constant
does not change ranks. The command runner will be connected in a later split.

## Table 6.1 B1 regression

The saved-decision replay needs only the base package and test tools, runs on
CPU, and loads no model, checkpoint, HDF5 or pickle. In a fresh clone:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q -s tests/test_b1_regression.py
# With the external frozen-input reference configured:
export B1_REGRESSION_REFERENCE=/chosen/reference.json
python -m pytest -q -s tests/test_b1_regression.py
```

The tiny fixture always runs. The real-data test skips only when the environment
variable is unset or empty; configured missing files, bad hashes, incomplete
windows, or differing candidate-0 chunks fail. Expected means and 95% intervals
are the printed values in Table 6.1, `tab:branch1_baseline`, from the corrected
thesis. Each comparison prints its unrounded value and absolute difference.
Means must match after rounding to the table's printed precision. Interval
endpoints allow an absolute difference of 0.05 in table units (metres or degrees),
as approved for the known bootstrap-RNG difference: the DP rotation upper bound
replays as 40.396584682524 degrees versus the printed 40.42 degrees. This interval
tolerance does not relax the mean checks.
Translation is the historical RMS-per-axis convention; rotation is degrees.
All windows across seeds 42/43/44 contribute to the mean. Intervals use 2,000
draws resampling seeds, then episodes within each sampled seed, with random seed
20260907. Episode order follows first appearance in the saved decisions.

Keep the reference JSON and research artifacts outside this repository. Its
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
