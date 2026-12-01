# ARCHITECT weighted and constrained surface fitting

The same linear solver is used for ZAFF weak-tail compression and for future
energy or property surfaces. It distinguishes three classes of coefficients:

1. fixed coefficients copied from QM observables;
2. coefficients related by exact linear constraints;
3. genuinely free coefficients determined from weighted observations.

Fixed contributions are subtracted first. For `C c = d`, ARCHITECT constructs
a particular solution and the null-space basis `Z`, and fits only
`c = c_particular + Z z`. Constraints are therefore exact and inconsistent
ones fail before the observational fit.

Weights are products of a base vector and named components. Typical components
are point quality, property type, electronic-structure level and validation
selection. A zero total weight excludes a row from the solution but retains it
in residual and provenance reports.

The column-scaled SVD result records:

- all singular values, numerical cutoff and rank;
- the condition number of the identified subspace and whether the complete
  reduced problem is rank deficient;
- named null-space combinations and per-parameter identifiability;
- leverage and standardized weighted residuals for every observation;
- chi square, reduced chi square, weighted and unweighted RMS errors;
- covariance for absolute inverse-variance weights;
- covariance scaled by reduced chi square for relative weights;
- the corresponding selected covariance and correlation matrix;
- maximum exact-constraint error.

The request and result schemas are respectively
`matrix.architect.linear_fit.problem.v1` and
`matrix.architect.linear_fit.result.v1`. The CLI is:

```bash
architect fit-surface problem.json --output result.json
```

## Multi-component property surfaces

Property surfaces use the same numerical contract rather than a separate fit.
For components `alpha` and basis functions `phi_k(q)`, ARCHITECT writes

`P_alpha(q) = sum_k c_{alpha k} phi_k(q)`.

The design is assembled blockwise but solved jointly. Component-local fixed
coefficients and constraints encode selection rules such as a forbidden dipole
derivative. Constraints written with qualified names (`alpha::phi_k`) can also
couple Cartesian or tensor components exactly. Point, property and accuracy-
level weights remain separate named factors.

The result stores a component-by-basis coefficient matrix and the full joint
covariance. Given analytic basis derivatives, property values, Jacobians and
Hessians follow by direct contraction; no finite differences are introduced by
the property-surface layer. This supports dipoles and polarizabilities for
intensities as well as arbitrary scalar or tensor observables.

```bash
architect fit-property-surface property-problem.json \
  --output property-surface.json
```

## Harmonic IR bridge

`matrix trinity ir-from-fchk` is the first complete property consumer. It
transforms Cartesian FCHK dipole derivatives to mass-normalized harmonic
coordinates, builds central `+/-h` observations, and fixes all components below
the declared symmetry threshold to exact zero before the joint SVD fit.
TRINITY contracts the resulting three-component surface with each normal
coordinate and converts the squared derivative norm to `km mol-1`. Both the
surface and intensity report retain the conversion factor, exact-zero count,
fit diagnostics and independent FCHK reference intensities.

The water regression in `benchmarks/architect/h2o_dipole` has eight exactly
forbidden coefficients and reproduces all three Gaussian intensities within
`1e-6 km mol-1`.
