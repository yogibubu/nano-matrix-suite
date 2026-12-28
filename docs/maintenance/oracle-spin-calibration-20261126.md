# ORACLE / internal xTB spin-gap calibration — 26 November 2026

The Fe spin-gap study is complete for the frozen acquisition panel. All 16
PBE0 states converged and passed their sector-specific local stability checks.
The aquated Fe(III) doublet has substantial spin contamination: its Wick
estimate of S² is 1.549009, versus 0.75 for a doublet. That complex is excluded
from quantitative validation. The resulting Fe profile is **not validated**
and does not replace the published atomic constants or any default.

## Sensitivities and consistent derivatives

The stationary Mermin free-energy sensitivities identify Fe dd as the useful
minimal adjustment. For the previous Fe²⁺ ion control, the gap derivative with
respect to Wdd is 8. For the hexaaqua control it is 7.493684; the sd and pd
derivatives are only 0.028879 and 0.038028. A uniform rescaling of every shell
coupling is therefore unnecessary. Previous unconstrained UKS diagnostics
also show why a converged fixed-MS state alone cannot certify a spin gap.

`SpinParameterProfile` optionally defines

```
Wdd(Fe, CN) = Wdd(published) + a + b CN/(1+CN)
```

CN is the resident GFN2 coordination number with the shared 24-bohr cutoff.
One owner supplies the energy, SCF potential, parameter sensitivities,
analytic nuclear gradient and complete analytic Hessian-vector products,
including coordination-response terms. Dense, sparse and ALPB paths use that
same functional. Profile fingerprints bind requests and checkpoints to the
scientific coefficients and parent atomic constants.

## Reference and fit protocol

All electronic work ran on verified `oracle.sns.it`, never on the laptop.
The reference is fixed-geometry gas-phase PBE0/def2-TZVP, grid level 3,
def2-universal-jkfit density fitting and 300 K fixed-channel Fermi occupations.
This compares Mermin free-energy gaps at that protocol, not optimized
adiabatic gaps or experimental spin-state energies.

Singlets use RKS and stability restricted to the common-orbital singlet
tangent. Open-shell states use UKS and fixed-channel collinear stability.
The actual unshifted Fock must reproduce the density within 2e-6 in the
maximum AO density element. Stability uses the analytic density-to-Fock
Jacobian, includes fractional-occupation directions, and applies a kinetic
congruence preconditioner that preserves inertia. Its dimensionless lowest
curvature is explicitly distinguished from a physical mode Rayleigh quotient.
Independent H₂ orbital-rotation energy checks qualify both singlet and
spin-breaking sectors, including a mode missed by the standard initialization
of the external stability solver.

Failed SCFs and instability-following attempts were retained. Five states
required bounded zero-temperature Newton seeds; those seeds were never
accepted as final references. The ordinary owner requalified them at 300 K.
The additional pre-fit spin diagnostics exclude absolute S² deviations above
0.1 or thermal occupation variance above 0.01; these are diagnostic gates,
not exact spin-eigenfunction certificates.

The four training complexes are Fe(II) aqua4, aqua6, ammine4 and ammine6.
The four independently frozen holdouts are Fe(II) carbonyl4 and carbonyl6,
and Fe(III) aqua6 and ammine6. Geometry and train/holdout assignments reside
in `benchmarks/oracle_spin/calibration_panel.py` and the compact certificate.
No holdout energy enters fitting or model selection.

Training-only leave-one-complex-out selection favors the constant-dd model:
linearized MAE 0.006508 Eh versus 0.008416 Eh for coordination dependence.
The nonlinear SCF fit converged in five parameter evaluations to
`a = -0.005576163870602167 Eh`, `b = 0`. Parameters and input fingerprints
were frozen before holdout prediction. Resuming that frozen fit reuses its
parameters rather than fitting again when reference availability changes.

| Evaluated set | Baseline gap MAE, kcal/mol | Candidate gap MAE, kcal/mol |
| --- | ---: | ---: |
| Four training complexes | 25.147 | 3.040 |
| Three usable independent holdouts | 35.583 | 15.936 |

The observed holdout improvement is about 55%, but the remaining error is
substantial and one required holdout is excluded. The declared promotion gate
requires all four training and all four holdout gaps, a holdout MAE reduction
of at least 10%, and no maximum-error deterioration exceeding 0.0015936 Eh.
Consequently `coverage_complete` and `validation_gate` remain false, and the
research profile has status `rejected`. No universal accuracy claim follows.

## Use, evidence and verification

ORACLE's API, CLI and GUI accept an explicit optional spin-profile JSON only
with the `matrix-spgfn2` population backend. The CLI flag is
`--population-spin-profile`. Ordinary calls retain the published constants.
The report's rejected profile is retained for reproducibility, not recommended
as a production replacement.

Compact fit inputs, predictions, exclusions and the research profile are in
`docs/reports/oracle_spin_calibration_20261126/`. The full reference records,
failed attempts, orbital checkpoints and native restart states are preserved
outside Git under
`/home/enzo/Documents/nano-matrix-oracle-spin-calibration-20261126` on Oracle.
Only source, tests and compact evidence belong in the commit.

Verification covers analytic parameter sensitivities, coordinate gradients,
complete dense/sparse Hessian products in gas and water, absence of AO
densification in the sparse route, checkpoint restart, stability-sector
separation, and GUI-to-CLI profile propagation. Source revisions reuse old
checksum-verified numeric checkpoints as density guesses only, with fresh
fixed-point qualification; old properties are not relabeled as new results.

The final targeted suite passed **286 tests**, with two optional-path skips
and no failures or errors. The frozen-fit restart reproduced its coefficients,
qualification and profile byte-for-byte without another optimization. The
compact verification record includes the full JUnit artifact fingerprint.
Commit and Oracle synchronization are local operations; no push is performed.
