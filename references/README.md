# Frozen result references

These JSON files contain aggregate values and fingerprints only. No dataset,
checkpoint, image, candidate action or per-window error is distributed.

`b1_table_6_1.json` records the six seed runs used for the corrected Table 6.1
baseline (DP and ACT, seeds 42/43/44), with exact manifest, decision, pool,
window-set and index SHA-256 hashes. The values were obtained using this repo's
`b1_regression.load_seed` and `summarize`: candidate 0 matches the policy chunk,
each run is complete and all six window sets agree. DP seed42 uses candidate-0
errors from the reviewed refit B2 pool; ACT seed42 uses the corrected policy.
The remaining seeds use the original complete B1 runs. All have 7,607 windows
and 3,229 episodes. Run IDs and hashes identify the private sources without
machine paths. The index hash is preserved from the run manifest.

```sh
python -m pytest -q -s tests/test_b1_regression.py
```

With no environment override, this validates saved summary values and provenance
structure. It cannot verify the unavailable source bytes or recompute errors.
Set `B1_REGRESSION_REFERENCE` to a separate full-input reference to replay and
hash-check private artifacts. An explicit missing reference fails. Translation
means use four decimal places; rotation uses two. Existing approved interval
endpoint tolerance remains 0.05 in table units for the known bootstrap RNG
stream difference (DP rotation upper: 40.39658468 vs printed 40.42 degrees).

`main_table_results.json` preserves the DP rows of
`multiseed_bootstrap_results.json` and the corrected ACT rows of the later
`results.json` CEMP report, each source report fingerprinted. ACT additionally
pins its contributing decisions. It includes the corrected ACT seed42 and
LeWM seed44, while the DP rows retain their archived report version. It is an
inventory of available values, not proof that every row matches the final thesis.
Negative translation percentages/rotation deltas mean lower error than B1.
Historical `pointworld` row keys denote the action-degradation control;
`lewm_action_prior` keys denote the training-action prior.

For primary DP/ACT results (`tab:dp_primary_results`, `tab:act_primary_results`),
`wm-candidate-selection summarize runs --runs-json RUNS.json --output-dir OUT`
writes per-run/pairwise numerical summaries from separately acquired runs.
`wm-candidate-selection summarize causal --run LABEL=RUN --output OUT.json`
analyzes validated causal runs. Neither command recreates the archived
multi-seed table layout or its exact bootstrap by itself. Native regeneration
requires EgoDex, checkpoints and model hardware. Thesis figure rendering and a
complete final-table generator are not included in this release.

`additional_results.json` freezes the archived DP B2 win/tie/loss percentages,
DP B2/B3 oracle headroom/capture intervals, and single-seed refit delta intervals,
with each original report fingerprinted. These are separate historical scopes,
not additional seeds or substitutions for the primary multi-seed estimates.
`wm-candidate-selection run oracle --help` describes the oracle calculation on
separately acquired candidate pools. Saved-pool analysis is CPU work; producing
the pools needs the original policies, data and models. Exact archived table
layouts and thesis figures have no public rendering command here.
