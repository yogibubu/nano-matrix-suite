# H2O → H2O+ : nonresonant SAM VPT2 qualification

The user requested both **B3LYP/6-31+G*** anharmonic calculations on **oracle**.
GDV Opt/Freq=Anharmonic finished normally for the neutral singlet and cation
doublet in 8.3 and 9.7 s wall time, respectively, using 4 threads/4 GB each.
Inputs and resource/request provenance are recorded in `launch_manifest.json`.
The remote directory is `/example/compute-workspace/sati_h2o_ionization_20261020`.
The native checkpoints remain there. Original logs and formatted checkpoints
are retained locally in `results/`; hashes are in `qualification.json`.

## GDV frequencies (cm^-1)

Order: bending, symmetric stretch, antisymmetric stretch.

| Molecule | Harmonic | GDV anharmonic fundamentals |
|---|---|---|
| H2O | 1663.1495, 3735.3209, 3859.5078 | 1608.4732, 3563.8367, 3670.1186 |
| H2O+ | 1483.1719, 3284.1761, 3344.3881 | 1414.6629, 3110.4610, 3153.1396 |

## Nuclear Franck–Condon factors

The same general SATI function is used without molecule-specific coefficients
or empirical frequency changes. Both wavefunctions are corrected through
mechanical second order. The operator is a unit constant, so the results are
nuclear FC factors for ionization, not bound-bound electric-dipole strengths or
absolute photoionization cross sections.

| Final occupations (bend,sym,antisym) | Harmonic | Strict VPT2 order 2 |
|---|---:|---:|
| 000 | 0.76057498 | 0.76698331 |
| 100 | 0.04827617 | 0.03826691 |
| 010 | 0.16689809 | 0.15325578 |
| 001 | 0 | 0 |
| 200 | 0.00001463 | 0.00268945 |

All amplitude orders are checked independently by tensor Gauss-Hermite
integration (12^3 points), using the physical oscillator normalization and
coordinate Jacobian directly. The polynomial degree of the selected
wavefunctions is below the grid's exact integration degree. The maximum
amplitude error is below 2e-12 (actual value in `qualification.json`).

The 200 band illustrates why selecting targets solely by harmonic intensity
can miss intensity acquired perturbatively. This is an explicit five-target
qualification, not a complete-spectrum or 99% convergence claim.

### Physical scope

This comparison uses the **rectilinear quartic potential printed by GDV**.
All six symmetry-allowed cubic and nine allowed quartic coefficients are
present for both three-mode molecules; the explicit harmonic/anharmonic mode
mapping is applied before use. Coefficients are limited to the printed FI
precision (five decimals). Missing forbidden coefficients are zero.
GDV's quoted total anharmonic frequencies additionally include rovibrational
kinetic/Coriolis contributions, which are not included in this potential-only
comparison. The new general SAM API supports curvilinear G'/G'' separately;
those operators are covered by independent matrix tests and a native ESALC
field comparison. No equivalence of the potential-only spectrum to the full
GDV energy convention or to experiment is claimed.

Rerun the analysis, without any QC jobs:

```sh
python benchmarks/sati_h2o_ionization_b3lyp/compare.py
```

`inputs/run.sh` is the two-job GDV launcher for oracle. Reproducing the QC jobs
requires a new explicitly authorized calculation directory; running the
comparison never launches GDV. The original run completed before formchk was
applied separately because oracle has no `rg` executable; the saved launcher
uses `grep` for its normal-termination check. Neither QC job was restarted.

## HDC unitary normal-form qualification

`qualify_hdc.py` exercises the shared TRINITY/SATI normal-form completion,
harmonic dipole derivatives and vibrational/vibronic hot bands at 500 K.
It starts no QC jobs. Negative pure bending quartics, -64.22779 cm^-1 for H2O
and -91.83048 cm^-1 for H2O+ in reduced FI convention (potential FI/24), are
retained unchanged and require no opt-in for this perturbative formulation.

The default is `formulation="normal_form"`: V4 enters the effective normal
form and the second unitary generator, rather than a global variational
polynomial. Source equations and the perturbative proof are documented in
`docs/science/HDC_UNITARY_NORMAL_FORM.md`. There is no artificial sextic,
damped coefficient or molecule-specific correction.

A support sweep 6, 8, 10, 12, 14, 16, 18 records energies, subspace overlaps
and boundary weights. The first six energies are unchanged from support 10
onward. Final 16-to-18 subspace audits pass; the smallest squared overlap is
about 0.999999975 and the largest boundary weight about 7e-9. Separate
14-to-16 FC/hot-band contractions change amplitudes by about 7e-9 and
strengths by about 1.1e-8. Exact values, timings and hashes are in
`hdc_qualification.json`.

For comparison only, `formulation="quartic_variational"` reproduces the old
spurious low-state behavior with the same fields: the cation's third root
moves by about 931 cm^-1 from support 16 to 18. That is a failure of global
variational extrapolation of the local polynomial, not grounds for rejecting
negative quartics in perturbation theory.

Normal-form vibrational dipole closure is independently checked. General
regressions test inverse-pair limits for cubic and quartic couplings, covariance,
normalized VPT2 asymptotics with negative quartics, scalar/tensor operators,
thermal detailed balance, and hot-band population conventions. The nuclear
FC ionization example and the IR strengths remain potential-only and use
harmonic electrical derivatives. The converged low-energy normal form does
not assert a globally confining PES or validate arbitrarily high temperatures.
