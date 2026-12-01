# BDPCS3 additional-pair audit

The frozen higher-order model was applied to all four BDPCS3 pairs absent as
canonical records from its 470-pair training dataset. The source geometries
are existing KeyMaker/MATRIX-GFN2 minima; the targets are existing BDPCS3
geometries. No model weights were changed. `run.py` verifies the hashes of
the frozen dataset, model, source geometries, and reference geometries before
scoring the production Cartesian correction and equilibrium rotational
constants.

This is **not** an independent prospective validation. Two pairs are
duplicate-source aliases of training records, and two have almost identical
source geometries but conflicting reference labels. All four have heavy-atom
scaffolds already represented in training. Their scores are useful as a
consistency check only.

| Metric (mean over four aliases) | MATRIX-GFN2 | Corrected |
|---|---:|---:|
| Heavy-atom RMSD, Å | 0.02061 | 0.00995 |
| Bond MAE, Å | 0.00740 | 0.00143 |
| Angle MAE, degrees | 0.721 | 0.219 |
| Mean absolute A/B/C error against BDPCS3, % | 0.480 | 0.275 |

All four heavy-atom RMSDs improved, but the B and C rotational-constant
errors worsened for one triptamine and one deoxyribose conformer. The full
per-molecule metrics and alias provenance are written to `report.json` by
`run.py`. Rotational constants here are equilibrium values computed from
Cartesian geometries, not experimental ground-state constants.

The separate three-fold, scaffold-held-out validation remains the appropriate
estimate on the available LCB26 BDPCS3 references. A genuine prospective
test requires a new independently sourced DPCS3/BDPCS3 molecule whose
scaffold and optimized source geometry have not entered the model dataset or
architecture-selection campaign.
