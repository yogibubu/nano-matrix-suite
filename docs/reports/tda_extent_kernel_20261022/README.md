# Default extent-dependent exchange inside imported TDA

The adopted default is **beta=0.5**. Explicit zero reproduces the undamped
model. **Known exception: uracil worsens from +0.2240 to +0.5956 eV** for
the assigned PBE0/AVTZ Rydberg target. `default_model.json` records this
selection separately from the frozen numerical grid.


## Model

The modified semiempirical integral is `K_new=(I_occ tensor F) K_original (I_occ tensor F)`. The fixed ground-reference filter is `F(q)=[1+beta*max(q/q0-1,0)]^(-1/4)` in the eigenbasis of the centered virtual r^2 operator. Its center is the mean occupied orbital centroid; q0 is the largest eigenvalue of the occupied centered r^2 operator. Both are invariant to coordinate origin and occupied rotations. The full matrix function transforms covariantly under virtual rotations.

Two virtual vertices yield a diagonal K attenuation proportional to inverse radius for very diffuse virtuals. There are no state-specific weights or target energies in the operator. Original Ohno Coulomb, orbital energies, Fock and a_response=.225 are fixed. Only dipoles and the AO r^2 matrix are required; no primitive basis, model-potential integrals or backend ERIs are used in production.

The initial half-power control was archived separately on Oracle; its 1/radius^2 asymptotic behavior was corrected before inspecting outcome energies. This is a mathematical model amendment, not an energy fit.

## Maximum errors on identical tracked states

| Molecule / family | States | beta=0 | beta=.25 | beta=.5 | beta=1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| pyridine / rydberg | 7 | 0.9509 | 0.6162 | 0.4702 | 0.4701 |
| pyridine / valence | 4 | 0.5350 | 0.5551 | 0.5683 | 0.5914 |
| pyrrole / rydberg | 5 | 1.2164 | 0.9088 | 0.7685 | 0.6271 |
| imidazole / rydberg | 4 | 0.9543 | 0.5339 | 0.3917 | 0.2497 |
| cytosine / rydberg | 1 | 0.4846 | 0.3337 | 0.2481 | 0.1423 |
| cytosine / valence | 5 | 0.1766 | 0.1730 | 0.1703 | 0.1757 |
| thymine / rydberg | 3 | 0.4354 | 0.3409 | 0.4027 | 0.4881 |
| thymine / valence | 4 | 0.2056 | 0.2020 | 0.1995 | 0.1958 |
| uracil / rydberg | 1 | 0.2240 | 0.4670 | 0.5956 | 0.7489 |
| uracil / valence | 4 | 0.1825 | 0.1769 | 0.1729 | 0.1671 |
| ALL / rydberg | 21 | 1.2164 | 0.9088 | 0.7685 | 0.7489 |
| ALL / valence | 17 | 0.5350 | 0.5551 | 0.5683 | 0.5914 |

Errors are eV against frozen QUEST correlated vertical energies. All 21 previously assigned Rydberg targets remain in the common cohort. Missing valence targets are retained explicitly and excluded from matched means/maxima.

## Assessment

The spatial filter improves the overall Rydberg maximum, while uracil deteriorates. Valence energies and strengths are recomputed and can change; they are not artificially frozen. Beta=0.5 is adopted as the default model choice after this comparison, with the uracil exception explicit. It is not a universal fitted parameter. The beta coefficient is different from the calibrated posteriori scale.

## Implementation and validation

The `extent_exchange_damping` parameter defaults to 0.5 and modifies only K in `ImportedTDAOperator`; explicit None or zero preserves the undamped operator. Positive values require electronic dipoles and `radial_second_moment_ao`. The diagonal and matrix-vector products use the same filtered K. Canonical and projected spaces are supported. The response is re-solved with original root IDs tracked by overlap. No analytic nuclear derivatives are introduced. Applying the separate posteriori extent correction on top of an already filtered K is rejected.

Raw eigenvectors/filter matrices and the archived initial control remain under `/example/compute-workspace/MATRIX-runs/tda-pyridine-pyrrole-20261022-v1/docs/reports/`. Numerical residuals, Hermiticity, origin invariance, assignments and all requested targets are in `summary.json`. No external package is added to the production dependencies.

## Production API qualification

`api_validation.json` records successful checks at all four beta values on
all six references. The largest recomputed response residual is
2.82e-11 hartree; sampled diagonals agree exactly with matrix-vector products.
For imidazole the projected-space covariance error is 2.35e-14 hartree and
translation changes the operator action by less than 4.8e-15 hartree.
Occupied rotations change the spatial filter by less than 1.31e-12.
None/zero retains the original operator even without r^2 data; a positive
filter requires the additional monoelectronic matrix. These are numerical
implementation checks, not physical accuracy bounds.
