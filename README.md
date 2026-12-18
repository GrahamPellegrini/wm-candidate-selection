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
