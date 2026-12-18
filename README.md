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
