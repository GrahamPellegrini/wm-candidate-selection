# Third-party notices

This scaffold contains original package and repository setup code. It vendors no
upstream code, weights or datasets. The MIT license covers original code only;
installed dependencies keep their own licenses.

Before importing code, record its source, immutable revision, license and required
notices here. External model revisions and weight locations belong in
`config/models.yaml` after validation. Optional extras are dependency groups,
not model installers or verified complete training environments.

EgoDex data must be acquired separately under its own terms. DexWM upstream code
is subject to CC-BY-NC-4.0, and SMPL-X has separate noncommercial research terms;
neither is covered by this repository's MIT license. Optional upstream installation
and exact revision checks will be added with the model port.

## Data port provenance

Data and utility modules originate in Graham Pellegrini's original implementation
at source revision `8496263`. No dataset, model weights or upstream repository is
included. `data/wm_extraction.py` and `data/wm_dataset.py` reproduce DexWM's
EgoDex joint ordering, camera conventions and image preprocessing interface.
These interfaces must remain compatible with the separately acquired DexWM
implementation, which retains its CC-BY-NC-4.0 terms. This port does not relabel
upstream code or assets as MIT. External model execution and immutable upstream
revision validation belong to the subsequent model port.
