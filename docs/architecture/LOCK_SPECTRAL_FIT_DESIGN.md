# LOCK spectral fitting

## Scope

LOCK fits assigned rotational, fine-structure, hyperfine, and blended transition
frequencies.  The optimizer is independent of molecular class: a closed-shell
rotor, a radical, an integer-spin system with zero-field splitting, and a
multinuclear model use the same observation and parameter contracts.

The first literature regression uses six measured components of the HO2
`1_01 <- 0_00` transition.  It is a real weighted fit, but it is deliberately
not presented as a reproduction of the global fit in Chance et al.  Six lines
do not independently determine all rotational and spin tensors in that paper.

## Numerical method

The residual for line `i` is

```text
r_i = sqrt(weight_i) (nu_calc,i - nu_obs,i) / sigma_i
```

The default objective is ordinary weighted least squares.  `soft_l1` and
`huber` are available for exploratory robust fits. The bounded trust-region
reflective implementation is SciPy `least_squares`. Rigid-rotor fits of all
rotational and spin/hyperfine constants use Hamiltonian-level
Hellmann-Feynman eigenvalue derivatives; their batched expectation values are
evaluated by the C++ LOCK extension. LAM fits currently use bound-aware
three-point differences. Each forward evaluation uses the existing compiled
LOCK Hamiltonian assembly when `assembly_backend` is `compiled`.

The choices follow the established assigned-line workflow in Pickett's
SPFIT/SPCAT programs: assigned quantum numbers, experimental uncertainties,
blend weights, and constrained parameters are part of the fit input.  See
H. M. Pickett, *J. Mol. Spectrosc.* **148**, 371 (1991),
<https://doi.org/10.1016/0022-2852(91)90393-O>, and the
[SPFIT/SPCAT documentation](https://cdms.astro.uni-koeln.de/classic/predictions/pickett/spinv.html).

Parameter scaling, singular-value rank analysis, pseudoinverse covariance,
correlation diagnostics, and explicit rejection of rank-deficient solutions
reuse the numerical policy already present in MATRIX MORPHEUS.  The LOCK fit
keeps its own spectroscopy-specific residual and assignment layer.

## Assignments and blends

Every lower and upper level is selected by `N`, `two_J`, `two_F`, `Ka`, and
`Kc`.  `nuclear_path`, `lam_parent`, `torsional_state`, and `lam_symmetry` can
disambiguate larger coupling trees.  A selector must match exactly one level;
otherwise the fit stops.  LOCK does not pair lines by nearest frequency because
that objective changes discontinuously when two predictions cross.

A measured unresolved blend contains several assigned components and positive
weights.  Its calculated frequency is their weighted centroid.

The routine interface reads a CSV or TSV table with ordinary integer or
half-integer J and F values. `matrix lock fit` maps short names such as `DJ`,
`EPS`, `aF:H`, and `chi_aa:14N` to the stable paths below. KEYMAKER builds this
command from its Rotational spectroscopy panel. The JSON contract remains the
advanced interface for blends, term values, tied parameters, and priors. SPFIT
`.lin` input is accepted as a compatibility import.

## Fixed theoretical values and theoretical priors

A parameter absent from `variables` stays fixed at the supplied value.  This is
the preferred treatment for a reliable theoretical value that the experiment
does not determine.

A variable can instead contain a Gaussian prior:

```json
"prior": {"value": 6000.0, "sigma": 20.0}
```

LOCK appends `(p-p_theory)/sigma_theory` as a pseudo-observation.  The result
reports two ranks:

- `identifiability.data` uses only experimental lines;
- `identifiability.augmented` includes theoretical priors.

Thus a prior can stabilize a fit without claiming that the experimental data
determine the parameter.  A converged optimizer with deficient augmented rank
has status `rank_deficient` and `success=false`.

## Parameter paths

- `rotor.A_MHz`, `rotor.B_MHz`, `rotor.C_MHz`
- `rotor.quartic_MHz.0` through `.4`
- `rotor.sextic_MHz.0` through `.6`
- `electron.isotropic_spin_rotation_MHz`
- `electron.anisotropic_spin_rotation_tensor_MHz.aa` through `.bc`
- `electron.zero_field_splitting_tensor_MHz.aa` through `.bc`
- `nucleus:LABEL.fermi_contact_MHz`
- `nucleus:LABEL.isotropic_nuclear_spin_rotation_MHz`
- `nucleus:LABEL.quadrupole_tensor_MHz.COMPONENT`
- `nucleus:LABEL.electron_nuclear_dipolar_tensor_MHz.COMPONENT`
- `pair:LEFT|RIGHT.isotropic_MHz`
- `pair:LEFT|RIGHT.dipolar_tensor_MHz.COMPONENT`

Tensor component names are `aa`, `bb`, `cc`, `ab`, `ac`, and `bc`.  Since
rank-two Hamiltonians remove the isotropic trace, fitting all three diagonal
Cartesian components independently is intrinsically redundant.  The SVD rank
diagnostic detects this.  Tied `targets` can encode a traceless parameterization
or any fixed linear ratio.

## Uncertainty output

The result contains the weighted chi-square, degrees of freedom, reduced
chi-square, residual statistics, scaled singular values, numerical rank,
condition number, local covariance, standard errors, the full correlation
matrix, correlations above 0.95, and active bounds.  With robust losses the
reported covariance remains a local approximation.

The observed/calculated catalog carries the propagated one-sigma uncertainty
of every fitted prediction, computed as `sqrt(g C g^T)` from its local
parameter gradient and covariance. Standardized residuals above the configured
threshold are flagged; robust losses never silently delete observations.

By default the rigid spin/hyperfine fitter follows each assigned state by
maximum eigenvector overlap within its complete `F` block.  This keeps the
residual and its Hellmann-Feynman Jacobian continuous through avoided
crossings.  `options.tracking="labels"` retains label matching for deliberately
diabatic workflows; `options.jacobian="three_point"` provides a numerical
cross-check.

## Multi-dataset and LAM fits

The global fitter minimizes one residual vector across multiple datasets and
isotopologues. A global variable maps linearly to one or more system-specific
parameter paths, which supports shared constants, isotope scaling relations,
and independent band origins in the same rank and covariance analysis.

The LAM fitter operates on the existing DVR surface artifact. It can vary
Fourier potential coefficients, global or component scales of `F`, `rho`, and
`R`, and writes a fitted surface. Levels can be selected by labels, by a
reference eigenvector index, or by a persistent `state_id` plus a reference
term value. Assigned transition networks are reduced to term values with a
sparse weighted least-squares solve. Within each `J`, torsional-symmetry, and
torsional-state sector, a global Hungarian assignment binds those identities
to unique reference eigenstates. A soft label prior resolves only
near-degenerate levels. Every later Hamiltonian evaluation follows the bound
states by eigenvector overlap, keeping the residual continuous through avoided
crossings and spectroscopic label changes.

## Literature regression

The HO2 source is K. V. Chance et al., *Far-Infrared Spectrum of HO2*,
*J. Mol. Spectrosc.* **172**, 407 (1995),
<https://doi.org/10.1006/jmsp.1995.1188>.  LOCK varies three combinations that
have full numerical rank in the six-line subset and fixes the remaining
published constants:

| parameter | fitted value (MHz) | local standard error (MHz) |
|---|---:|---:|
| isotropic electron spin rotation | -16662.28381 | 0.04444 |
| proton Fermi contact | -27.59079 | 0.09103 |
| proton dipolar `aa` | -7.95986 | 0.25995 |

The fit has chi-square 0.9962 for 3 degrees of freedom, an RMS residual of
0.03605 MHz, and a maximum absolute residual of 0.05216 MHz.  The executable
regression is `tools/validation/fit_lock_ho2.py` and its saved result is
`docs/reports/lock_ho2_literature_fit_20261015.json`.

An expanded regression reads all 34 Saito microwave measurements from the
official JPL SPFIT archive, including unresolved components. It holds the
later JPL rotational and centrifugal-distortion constants fixed and fits eight
rigid spin/hyperfine tensor elements. The RMS residual is `0.2292 MHz`; the
reduced chi-square of `18.37` records the limitation of omitting spin-rotation
centrifugal-distortion operators. The source hash and derived line subset are
retained in the report generated by `tools/validation/fit_lock_ho2_saito.py`.

The LAM regression uses the theoretical transition set archived at DOI
`10.5281/zenodo.23365308`, as permitted for theory-constrained fits. It fits
four independent potential, kinetic, rho, and rotational-metric scales to 89
transitions and recovers all four unit scales within `3e-8`. This is a
repository-data recovery test rather than an experimental fit. Run it with
`tools/validation/fit_lock_zenodo_lam.py`.
