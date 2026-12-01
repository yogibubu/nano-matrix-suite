# ORACLE PIC force-field validation

This benchmark separates deterministic contract coverage from quantum-chemical
calibration.

- `corpus.toml` covers ordinary and linear bends, Morse/inverse-distance
  stretches, pseudo-bonds, torsions, polycycles and transition-metal topology.
- `remote_scans.toml` defines short B3LYP/6-31G(d) diatomic scans used to fit
  the empirical Morse range scale.
- glycine II is the molecular round-trip case. Its versioned B3LYP
  `6-31+G(d)` FCHK fixture supplies the local reference; a fresh Gaussian 16
  frequency calculation is used for the independent remote audit.

Run the deterministic corpus with:

```bash
source scripts/matrix_env.sh
matrix-set
python tools/benchmarks/oracle_force_field_validation.py corpus \
  benchmarks/oracle_force_field/corpus.toml \
  --output benchmarks/oracle_force_field/results/local-corpus.json
```

Fit completed scan CSV files with:

```bash
python tools/benchmarks/oracle_force_field_validation.py calibrate \
  benchmarks/oracle_force_field/remote_scans.toml \
  --scan-dir benchmarks/oracle_force_field/data/scans \
  --output benchmarks/oracle_force_field/results/morse-calibration.json
```

The three remote scans each contain eight normally terminated Gaussian 16
points. Their Morse RMSE values are 86--132 microhartree and their fitted scales
are 1.506 (H2), 2.215 (HF) and 2.631 (CO). The median, 2.215, is the provisional
runtime default. It remains descriptive until the element, bond-order and
electronic-structure corpus is enlarged and must not be presented as a
universal force-field constant.

`results/local-corpus.json` records the deterministic 11-case contract suite:
the three diatomics, water, ammonia, carbon dioxide, acetylene, glycine II, a
water dimer, pagodane and ferrocene. Glycine uses a real Gaussian Hessian; the
other cases isolate functional and topology contracts without claiming QM
accuracy.

The glycine Gaussian round trip uses the explicit supported-subset contract.
The full ORACLE field is deliberately rejected because Gaussian cannot encode
all retained PIC couplings, pseudo-bonds and out-of-plane definitions. The
generated `.gjf.audit.json` is part of the result and must accompany any
reported Gaussian calculation. Gaussian 16 reads the parameter deck and
terminates normally with all 24 vibrational modes. Four are imaginary in this
deliberately incomplete subset, an expected warning that successful format
interchange is not force-field equivalence. The exact checks are recorded in
`results/glycine-g16-round-trip.json`.

## Hessian spectrum and model ablation

The comparison is made directly on the 24 eigenvalues of the Cartesian
Hessian after projecting the common six-dimensional translation/rotation
space. No GF transformation is performed: all models use the same geometry and
therefore the same metric.

```bash
python tools/benchmarks/oracle_force_field_validation.py spectral-error \
  runs/oracle-force-field/glycine/glycine_ii.xyzin \
  runs/oracle-force-field/glycine/glycine_ii_freq.log \
  runs/oracle-force-field/glycine/glycine_ii_oracle_subset_v5.log \
  --output benchmarks/oracle_force_field/results/glycine-hessian-spectral-error.json
```

The dense PIC projection reproduces the QM eigenvalue spectrum to a relative
L2 error of `1.53e-11`, showing that the PIC span itself loses no vibrational
information. The default sparse typed field has a 30.41% error and three sign
changes; the audited Gaussian subset has a 30.14% error and four sign changes.

The ablation varies ten typing scales, eleven coupling thresholds, every subset
of the four allowed chemical coupling classes, and removes the chemically
allowed couplings one at a time in normalized-magnitude order. Complexity is
reported as independent native bonded scalars plus one scalar per coupling;
the number of atomic and primitive classes is kept separately.

For glycine, merging atom environments is not justified: the best models keep
10 atomic and 43 primitive classes. The minimum-error chemical model retains
bond--angle and geminal bond--bond terms above 0.005 (41 couplings, 128 fitted
scalars) and has a 17.54% relative spectral error. The high-fidelity 5% rule
selects the same two classes above 0.05 (24 couplings, 111 scalars, 18.09%). The
balanced Pareto knee retains only five geminal bond--bond couplings above 0.10
(92 scalars, 20.04%). These are glycine results, not global defaults; the same
ablation must be repeated on a chemically broader QM-Hessian corpus before
changing the production typing thresholds.
