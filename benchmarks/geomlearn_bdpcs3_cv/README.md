# BDPCS3 grouped cross-validation

This experiment treats BDPCS3 geometries as the reference. It uses no
experimental rotational constants. The 470 paired LCB26 records include 152
BDPCS3 pairs and 318 PCS2 pairs. The latter are training support only; the
reported scores concern BDPCS3 pairs.

`run.py` deterministically partitions the BDPCS3-containing heavy-atom
scaffold groups into three folds. For each fold it trains a new network from
scratch on the other groups, with a separate scaffold-disjoint validation
partition used for early stopping. The held-out fold never enters the training
or validation score. The architecture is fixed to the previously selected
96-wide, 3-layer bond-focused network; this run does not search architectures,
weights, or hyperparameters on the held-out folds. Every BDPCS3 pair is scored
exactly once out of fold.

The source is the previously archived KeyMaker/MATRIX-GFN2 minimum. The target
is the archived BDPCS3-legacy Cartesian geometry; its SHA-256 must match the
prepared dataset. Predictions are realized as Cartesians with the same
postprocessor used by LINK. The report compares source and corrected bond/angle
MAE against BDPCS3 and all-/heavy-atom RMSD after all-atom rigid alignment. It also
reports the subset with geometrically identified intramolecular hydrogen-bond
candidates. These are candidate contacts, not a chemically certified hydrogen-
bond assignment.

## Results (152 BDPCS3 geometries, 52 scaffold groups)

| Metric | MATRIX-GFN2 | Corrected | Paired change, 95% scaffold-bootstrap interval |
|---|---:|---:|---:|
| Bond MAE, Å | 0.00613 | 0.00268 | -0.00345 [-0.00448, -0.00258] |
| Angle MAE, degrees | 0.605 | 0.429 | -0.177 [-0.217, -0.145] |
| All-atom RMSD, Å | 0.04798 | 0.04972 | +0.00173 [-0.00143, +0.00535] |
| Heavy-atom RMSD, Å | 0.03746 | 0.04185 | +0.00439 [-0.00017, +0.00994] |

The error decrease in bonds and angles is consistent across scaffold-cluster
bootstrap samples. Cartesian RMSD does **not** show a reliable improvement;
its confidence intervals include zero. All 152 Cartesian realizations
converged. For the 93 records with candidate hydrogen bonds, bond MAE is
0.00663 → 0.00255 Å and angle MAE is 0.610 → 0.442 degrees; heavy-atom RMSD
is 0.04164 → 0.04294 Å. The full-data LINK default checkpoint has not been
altered by this validation.

Run from an activated nano-MATRIX environment:

```sh
python benchmarks/geomlearn_bdpcs3_cv/run.py
```

The script writes an incremental `report.json` after each completed fold so
results remain inspectable if the run is interrupted. The original full-data
model used to design this architecture was developed on these data, so this is
out-of-fold evaluation, not an independent prospective dataset.
Run `analyze.py` after all folds to reproduce `summary.json` and its 5000
paired scaffold-cluster bootstrap resamples.

## Explicit 1–2/1–3/1–4 network

`run_higher_order.py` repeats the **same three scaffold folds** with new
models trained from scratch. The new input labels graph distances 1–2, 1–3,
and 1–4 explicitly; the network additionally predicts periodic 1–4 torsion
corrections. Cartesian realization fits the new torsion targets together with
bond and angle targets. The v5 checkpoint is not used for weight initialization.

| Out-of-fold metric | Previous network | Higher-order network | New − old, 95% paired scaffold-bootstrap interval |
|---|---:|---:|---:|
| Bond MAE, Å | 0.00268 | 0.00273 | +0.00005 [-0.00010, +0.00018] |
| Angle MAE, degrees | 0.429 | 0.412 | -0.017 [-0.031, -0.002] |
| All-atom RMSD, Å | 0.04972 | 0.04485 | -0.00486 [-0.00941, -0.00071] |
| Heavy-atom RMSD, Å | 0.04185 | 0.03360 | -0.00825 [-0.01425, -0.00352] |

The new model improves heavy-atom RMSD in 117/152 geometries relative to raw
MATRIX-GFN2. Its heavy-atom RMSD is 0.03715 Å on the 93 records with
intramolecular hydrogen-bond candidates versus 0.04294 Å for the previous
network. The bond MAE change between networks is not resolved by the bootstrap
interval. `compare_models.py` reproduces the paired comparison from the saved
out-of-fold reports. The fold checkpoints and their hashes are recorded in
`report_higher_order.json`.
