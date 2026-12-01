# Relaxed Qim Paths with Curvilinear SONIC Generalized Normal Modes

## Purpose and ownership

This workflow combines three MATRIX responsibilities: SMITH constructs one
frozen nonredundant SONIC contract, LINK realizes the path displacement and
relaxes its transverse variables, and GF constructs the path and transverse
generalized normal modes and evaluates their couplings.

The path follows the relaxed `Q_im` principle of Wang and Bowman, while the
transverse analysis uses curvilinear internal-coordinate generalized normal
modes in the sense of Truhlar and co-workers. Cartesian and curvilinear modes
coincide at a stationary point, where the gradient is zero, but not elsewhere.

## Saddle-point contract

For a SONIC force-constant matrix `F` and Wilson matrix `G`, GF obtains the
unique negative direction `l_im` of a first-order saddle and normalizes it as

```text
l_im.T @ inv(G) @ l_im = 1.
```

The protected covector is `c = inv(G) @ l_im`. LINK restricts each nonlinear
back-transform correction to the null space of the Cartesian constraint row
`c.T @ B`. This generalizes the previous corrector, which could protect only
individual named SONIC rows.

Public entry points are `matrix_gf.sonic_qim_direction`,
`matrix_trinity.qim_displaced_sonic_values`, and
`matrix_link.constrained_internal_coordinate_step(...,
protected_combinations=...)`.

## Curvilinear Hessian away from a stationary point

Let `x` be Cartesian coordinates, `q` the SONIC coordinates, `B = dq/dx`, and
`A = dx/dq` the mass-weighted Wilson back-transform. At a nonstationary point,

```text
F_q = A.T @ H_x @ A + sum_a g_x[a] * d2 x[a] / dq dq.
```

MATRIX evaluates the complete expression by central finite differences of the
internal gradient `g_q = A.T @ g_x`. This retains the gradient-times-coordinate-
curvature term without explicit second derivatives of every SONIC coordinate.
When `g_x` vanishes, the ordinary Wilson transformation is returned exactly.

The public entry point is `matrix_gf.curvilinear_sonic_force_constants`.
This term—not a mere pointwise rotation or rediagonalization of a Cartesian
Hessian—is what makes the generalized normal modes curvilinear.

## Transverse modes and diagnostics

For a local path tangent `l`, GF constructs `Z` such that

```text
Z.T @ inv(G) @ Z = I
l.T @ inv(G) @ Z = 0
```

and diagonalizes `Z.T @ F_q @ Z` in the `3N-7` transverse subspace. `F_q` must
be the curvature-corrected internal Hessian. Outputs include the transverse
fraction of the metric-scaled gradient and the maximum normalized
path/transverse Hessian coupling. The corresponding public entry points are
`matrix_gf.sonic_transverse_modes` and
`matrix_trinity.qim_transverse_coordinate_model`.

SONIC is intended to reduce residual couplings by following chemically natural
stretches, bends, torsions, and out-of-plane motions. The reduction must be
measured by comparing Cartesian and curvilinear off-path blocks along the path;
it is not assumed by construction.

## Intended H2CO workflow

1. Locate and verify the planar first-order saddle.
2. Compute its L0 gradient/Hessian and construct the frozen SONIC contract.
3. Obtain `l_im` from the SONIC Wilson problem.
4. Generate positive and negative `Q_im` predictors.
5. Use LINK to relax the transverse SONIC subspace at fixed `Q_im`.
6. Evaluate energy, gradient, and required Hessian information at accepted
   points.
7. Form both rectilinear Cartesian and curvature-corrected curvilinear SONIC
   transverse modes.
8. Compare their frequencies and off-path coupling matrices along the path.
9. Solve the one-dimensional variable-metric Hamiltonian only after the
   transverse-gradient and coupling diagnostics pass.

The historical H2CO angular scan predates this contract. It checks DVR
interpolation and grid convergence but is not a `Q_im`/curvilinear-SONIC
validation.

## Validation

The tests check Wilson-metric normalization, path removal, the analytic
curvature term for `q=x^2`, exact stationary-point equivalence, protection of a
delocalized LINK constraint, and construction of the transverse optimizer
model. See `tests/test_matrix_reaction_path.py`, `tests/test_matrix_qim_link.py`,
and `tests/test_matrix_nonlinear_coordinates.py`.

## Method references

- G. A. Natanson et al., *J. Chem. Phys.* **94**, 7875–7892 (1991),
  DOI: 10.1063/1.460123.
- C. F. Jackels, Z. Gu, and D. G. Truhlar, *J. Chem. Phys.* **102**,
  3188–3201 (1995), DOI: 10.1063/1.468630.
- K. A. Nguyen, C. F. Jackels, and D. G. Truhlar, *J. Chem. Phys.* **104**,
  6491–6496 (1996), DOI: 10.1063/1.471369.
- Y.-Y. Chuang and D. G. Truhlar, *J. Phys. Chem. A* **102**, 242–247
  (1998), DOI: 10.1021/jp9724028.
- Y. Wang and J. M. Bowman, *J. Chem. Phys.* **129**, 121103 (2008),
  DOI: 10.1063/1.2978230; **139**, 154303 (2013), DOI: 10.1063/1.4824713.
