# Reproduction matrix

Scope: the corrected provisional thesis linked from the [thesis page](https://grahampellegrini.github.io/online-dossier/masters/), checked 2026-12-23.
Commands run from the checkout after README installation. `python scripts/run.py`
is abbreviated `run` below. A command with `--help` identifies the retained
interface, not a fully specified recreation of a published experiment. Exact
run manifests, checkpoints and saved pools are not distributed. **Partly** means
code exists but the published numerical result cannot be replayed from this clone.
**No** means this repository has no reproduction command for that item.

| Thesis item | Command or interface | Needs | Reproducible here |
|---|---|---|---|
| Synthetic correctness, not a thesis result | `bash scripts/smoke.sh` | CPU only | Yes |
| Table 4.1 split counts; Figure 4.1 window rule | `run index windows --help` | CPU, EgoDex, cumulative split manifest | Partly |
| Table 5.1 training settings; Table 5.5 backbone sources | `run converge plan --output plans.json` | CPU for plan; GPU/data/weights for execution | Partly; historical timings not replayed |
| Table 5.2 input/output contracts | `python -m pytest -q tests/test_cli_artifact_integration.py` | CPU | Partly; synthetic contracts only |
| Tables 5.3, 5.4 and B.5 ACT collapse; Figure 5.4 | `run train act --help`; `run freeze policy --help` | GPU, EgoDex, four retraining histories | Partly; no saved histories or plotting command |
| Table 5.6 training-action prior; Figure 5.7 | `run extract action-stats --help`; `run evaluate training-action-prior --help` | CPU, EgoDex, frozen pools/statistics | Partly; diagram not generated |
| Table 5.7 margin calibration | `run evaluate guard --help` | GPU, training validation index, weights, pools | Partly; calibration sweep not packaged |
| Table 6.1 and Tables B.7, B.8 B1 | `python -m pytest -q -s tests/test_b1_regression.py` | CPU, external B1_REGRESSION_REFERENCE plus six hash-pinned runs | Partly; real replay skips without external files |
| Tables 6.2, 6.3 and B.9-B.12 guards; Figure 6.1 | `run evaluate generic --help`; `run evaluate dexwm --help`; `run summarize causal --help` | GPU, EgoDex, checkpoints, frozen pools, training support | Partly; no released runs or figure renderer |
| Tables 6.4, 6.5 difficulty/abstention | `run summarize downstream --help` | CPU, saved per-window guard decisions | Partly; no exact quintile/abstention recipe released |
| Table B.1 state-change windows/support; Figure B.1 | None for exact historical sampling manifest | GPU, EgoDex, historical windows/support/pools | No |
| Table B.2 split scaling | `run train recipe --help`; `run summarize runs --help` | GPU, EgoDex, split-specific weights and runs | Partly |
| Tables B.3, B.4 loss scaling; Figure B.3 | `run converge plan --output plans.json`; `run summarize convergence --help` | CPU plan; trained cells, data and runtimes for losses | Partly; 42-cell schedule only, no plot renderer |
| Figure B.2 pool-size sweep | `run freeze policy --help`; `run rank windows --help` | GPU, EgoDex, checkpoints, multiple saved pools | Partly; sweep/figure recipe absent |
| Table B.6 runtime | `run evaluate generic --help` | Original hardware, weights, pools, timings | Partly; historical timing inputs absent |
| Tables 6.6-6.9; Figure 6.2 DiWA/CALVIN | None | External DiWA/CALVIN environment and artifacts | No; outside this EgoDex release |
| Tables A.1, A.2 semantic/exploratory pilots | None | External models and pilot artifacts | No; outside retained scope |
| Tables 1.1, 3.1-3.3, 4.2, 5.8, 8.1 | None | Thesis narrative and cited literature | No; descriptive tables, not generated outputs |
| Figures 2.1-2.10, 3.1-3.10, 4.2, 5.1-5.3, 5.5, 5.6, 5.8 | None | Thesis diagrams and upstream illustrations | No; artwork not bundled |

## Artifacts and interpretation

No trained thesis checkpoints, saved evaluation runs or real B1 reference files
are released here. No artifact release date is promised. Ask through GitHub
Issues about availability; dataset access remains subject to upstream terms.
Small frozen reference JSON values and hashes are permitted, but cannot replace
missing per-window inputs. The synthetic replay tests provenance failures and
aggregation; it does not reproduce Table 6.1's real data.

DP/ACT policies and the V-JEPA2 family use training seeds 42, 43 and 44.
LeWM checkpoints use actual training seeds 3072, 43 and 44; the checkpoint
labelled 42 was trained with seed 3072. DexWM is single-seed: convergence uses
label 42, and the separate fixed-budget recipe uses global seed 0. Consult each
manifest. LeWM convergence repeat labels do not imply identical historical GPU execution.
Translation `translation_l2` is RMS per axis, not Euclidean distance;
`translation_euclidean_m` is in metres and rotations are degrees. Model losses
are family-specific and cannot be compared as physical errors.

The B1 replay guide preserves the published precision and the documented 0.05
interval-endpoint tolerance. It verifies frozen aggregation, not raw-pose error
recomputation or model training. See [training recipes](training_recipes.md).
