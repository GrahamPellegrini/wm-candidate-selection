# Contributing

Use Python 3.10 or later. For CPU development:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
ruff check .
python -m pytest
python -m build
```

Keep one focused pull request per stage, with small meaningful commits and tests
for ported logic. Base each later stage on the previous stage branch until it is
merged. Only the owner merges into main. Include what changed, why, test evidence
and a `Door: two-way (...)` or `Door: one-way (...)` line in every pull request.

Keep data, results, recordings, images, LaTeX, weights, credentials, machine paths
and historical handover notes outside Git. Ignore patterns are a convenience;
check staged files before each commit. Preserve upstream attribution before
copying code. Use only EgoDex benchmark pathways.

Use the benchmark names V-JEPA2 + action head, V-JEPA2 no-AC,
action-degradation control, LeWM rollout, DexWM and training-action prior.
Internal `pointworld` paths denote the action-degradation control adapter.
Rename action-prior evaluation and statistics commands to training-action prior.
Document non-obvious logic and keep prose free of em dashes.
