# CH3SH RAM36 qualification (2019)

This example imports the complete public data set and 124-parameter Hamiltonian
of Zakharenko *et al.*, A&A **629**, A73 (2019), DOI
`10.1051/0004-6361/201935759`.  The source files and their SHA-256 hashes are
recorded in `source_manifest.json`.

## Reproduce the artifacts

Run from the repository root:

```bash
python examples/lock/ch3sh_ram36_2019/import_cdms.py --check
python examples/lock/ch3sh_ram36_2019/extract_parameters.py --check
python examples/lock/ch3sh_ram36_2019/evaluate_fixed.py --j-max 61 \
  --retained-torsional-states 5 --workers 4 \
  --parameter-overrides examples/lock/ch3sh_ram36_2019/published_refit_report.json \
  --check
python examples/lock/ch3sh_ram36_2019/fit_published.py --j-max 61 \
  --minimum-operator-order 2 --maximum-operator-order 12 \
  --base-parameters F,A,B,C,rho,V3,V6,D_ab,k4 \
  --scale-multiplier 10 --workers 4
```

The importer preserves 23,310 measured frequencies and 27,279 assigned
components through `J=61`.  The parameter extractor translates every operator
printed in the article into one or more Hermitian LOCK monomials and verifies
the stated Cs(ab) symmetry and Nakagawa order.

## Numerical result

The published table contains rounded constants.  Used literally, those values
give unblended RMS differences of 1.373 MHz for MW data and 12.265 MHz for FIR
data.  LOCK refines all 124 physical coefficients against the calculated
frequencies distributed with RAM36, using their published uncertainties as
Jacobian scales.  The complete `J <= 61` fit has numerical rank 124/124 and a
held-out RMS of 0.117 MHz.

The independent fixed-parameter evaluator then reproduces all 27,279 public
components with unblended RMS differences of 0.129 MHz for MW data and 0.126
MHz for FIR data.  All five qualification gates pass, including the 0.35 MHz
qualification gate.  The fitted parameter artifact reconstructs
the effective precision needed to reproduce the public RAM36 calculation; it
is not presented as a new fit to the original laboratory measurements.

`fit_published.py` uses analytic Hellmann--Feynman derivatives, the complete
response of the K-dependent contracted basis, pivoted-QR rank detection,
checkpoint continuation, and a 20% held-out frequency set.  The compiled
derivative kernels transform each eigenvector into the primitive torsional
basis once and apply factorized operators there, avoiding repeated contracted
matrix assembly.

Blend component intensities used by RAM36 are absent from the public fit files.
LOCK consequently uses equal component weights for blend-only diagnostics;
unblended metrics are reported separately.

## Performance and numerical-domain checks

The solver retains `5(2J+1)` levels in each A/E block at each individual
`J`, rather than allocating the `J=61` count to every lower block. This gives
a 1.34x solve speedup through `J=30`, with a maximum common-sector energy
difference of `1.5e-7 MHz`. The complete fixed-parameter `J<=61` evaluation
takes 59.25 s on the recorded Apple arm64 host, compared with 70.11 s before
adaptive retention, and preserves the same MW/FIR RMS values.

The Fourier basis is converged from `k_max=18` to 20 within `8.2e-7 MHz` for
the three observed torsional families through `J=61`. The 15-state
K-dependent torsional contraction is part of the finite RAM36 effective-model
definition. Reducing it to 14 states changes high-J term values by up to
87.9 MHz, while expansion to 16 states exposes nonphysical roots of the
high-order polynomial Hamiltonian. It must therefore remain fixed during
refinement.

Residual localization finds the largest RMS in the A block and the `J=30-39`
band. Local order-by-order Jacobian projections for orders 2 through 12 each
predict less than `1.4e-5 MHz` further RMS reduction, so an additional costly
refinement is not numerically warranted. Reproduce these checks with:

```bash
python tools/validation/benchmark_lock_ch3sh_ram36.py --repeats 1 --check
python tools/validation/converge_lock_ch3sh_basis.py --check
python tools/validation/diagnose_lock_ch3sh_residuals.py \
  --checkpoint /path/to/full-fit-checkpoint.json
python tools/validation/validate_lock_ch3sh_overlap_tracking.py --check
python tools/validation/decide_lock_overlap_refinement.py --check
```

`fit_published.py` enables a 5 MHz adaptive overlap window by default. Only
near-degenerate primitive vectors are retained, and the persistent reference
is updated through the fitter's accepted-step callback. Set
`--overlap-tracking-window-mhz 0` for the energy-anchor-only ablation.

The corresponding machine-readable reports are
`docs/reports/lock_ch3sh_ram36_performance_20261016.json`,
`docs/reports/lock_ch3sh_ram36_basis_convergence_20261016.json`, and
`docs/reports/lock_ch3sh_ram36_residual_diagnostics_20261016.json`.
