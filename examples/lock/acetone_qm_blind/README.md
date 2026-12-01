# Acetone: complete native reference fit and QM surface refinement

## Native ERHAM reference reproduction

LOCK's **general effective two-motion backend** reproduces the official
`ac10x-r3` demonstration for the **lowest excited torsional state**.
The source-derived offline fixture `erham_reference.json` retains all 876
transitions, original and final reference constants, weights and blends, and
SHA-256 identities of the primary files. No external executable is required.

```sh
python examples/lock/acetone_qm_blind/verify_erham_reference.py \
  --fit --out acetone_reference.json
```

All 754 unblended calculated frequencies agree with the printed reference
within 0.000050 MHz, its rounding resolution. An independent fit from the
original initial constants uses 671 positive-weight components, 621 independent
features after blend averaging, and the same 40 adjustable parameters through
J=38. The residual standard deviation is **2.41727712**, against **2.4172771**
for ERHAM; the unweighted feature RMS is **0.218665 MHz**. This full reference
fit does not have a held-out subset. The normalized weighted RMS (2.33813029)
has a different denominator and must not be called the residual standard deviation.

Original input/output can optionally be checked with `--source DIRECTORY`.
The primary archive is [the official ERHAM distribution](http://info.ifpan.edu.pl/~kisiel/introt/erham/).

## Explicit QM surface, with retrospective validation

The corrected example uses the full effective potential in Equation 5 and
mean kinetic matrix in Table 3 of Dalbouha, Al-Mogren, and Senent,
[ACS Earth Space Chem. 5, 890–899 (2021)](https://doi.org/10.1021/acsearthspacechem.1c00010).
`qm_effective_surface.json` includes both cosine and sine coupling terms.
The kinetic coefficients are means; a full coordinate-dependent kinetic
surface is not available in that source table. Initial rho magnitude and
orientation are transferred kinematic values, not ab initio predictions.

Physical source sigmas map to `(0,0)`, `(0,1)`, `(1,1)`, `(1,-1)`.
The declared excited manifold and ERHAM Ka-family/asymmetry-pair labels bind
states without using experimental frequencies to improve assignments.
The top-exchange action is C2 about b, with rho2 = (-rho1_a,+rho1_b,0).

```sh
python examples/lock/acetone_qm_blind/run.py --workers 1 \
  --out acetone_qm.json --check
```

The physical request is `physical_fit_request.json`. A matching output
checkpoint supplies accepted parameter values on subsequent runs. The
fixed Galerkin calculation reprojects the complete current Hamiltonian;
its space must then be independently enlarged and requalified.

The recorded 600-function fit retains seven QM predicates and the original
35/9 source-order training/validation partition. RMS values are **4.63862**
and **4.42313 MHz**. The partition has been inspected previously and is now
called retrospective validation, not a new blind experiment. The declared
100 MHz model-discrepancy scale is distinct from laboratory uncertainties
(0.02–0.10 MHz). Numerical frequency changes sum to below 10 Hz across
rebuilding, LAM enlargement, grid enlargement, and Fourier-cutoff refinement.
These results establish numerical convergence, not laboratory adequacy of
the mean-field QM model. Total ground-state QM quartics must not be added as
residual quartics on top of explicit LAM contributions.

The historical barrier-only example used an incorrect manifold and species
map. Its GHz residuals are superseded and are not evidence against the
corrected physical model. The old algorithmic replay requires the explicit
`--legacy-barrier-only` flag. Its internal helpers remain for archived
numerical diagnostics. Production solver code contains no acetone-specific
Hamiltonian or residual adjustment.
