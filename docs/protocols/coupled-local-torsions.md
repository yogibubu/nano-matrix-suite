# Coupled local torsions for KeyMaker

Workflow name: `coupled-local-torsions.v1`.
Registered protocol: `dvr-sparse-analytic-fit.v1`.
KeyMaker action: `dvr.fit_analytic_surface`.
Input schema: `matrix.dvr.analytic_surface_request.v1`, with
`family: periodic_hermite` and `workflow_id: coupled-local-torsions.v1`.
This is a specialization of the registered immutable acquisition policy, not a
replacement or a second electronic acquisition mechanism.

## General sequence

1. Define two physical local torsional phases in radians using SMITH's
   nonredundant curvilinear coordinates. Preserve the reactive coordinate and
   channel symmetry; do not identify the phases merely with low normal modes.
2. Use TRINITY's `coupled_periodic_reference` to eliminate the shared positive
   small-amplitude bath at fixed reaction progress. Retain the full relaxed
   phase Hessian and mass matrix. The coordinate-curvature contribution to the
   Hessian is included by the existing SMITH owner.
3. Freeze a finite acquisition plan, one periodic functional form, reflection
   symmetry, training configurations and independent validation configurations
   before acquisition. Reuse existing energies, gradients and Hessians. New
   configurations require explicit approval under the registered policy.
4. Call the KeyMaker action with the fields below. Missing derivatives are
   marked unobserved, never replaced by zero. The periodic Hermite owner fits
   the observed entries and preserves the reference energy, gradient and
   Hessian. All free coefficients must be identifiable from training data; a
   deficient rank prevents qualification even if a held-out energy happens to pass. A failed energy gate stops this stage without launching new jobs.
5. Generate every dense potential value from the fitted analytic function.
   Use LOCK's existing `matrix_rovib.lam_rotation.solve_lam_basis` with the full
   positive two-dimensional kinetic tensor and its consistent measure and
   geometric term. Qualify basis convergence separately from potential fitting.
6. Replace the two independent LAM spectra with the joint spectrum in the
   existing SAM–LAM–rotation convolution. Remove these torsions from the SAM
   field and count shared-bath relaxation once. Compare rates at unchanged
   electronic barriers; repeat along the reaction path when required.

## Request fields in addition to the existing periodic Hermite contract

- `phase_labels`: two distinct physical coordinate names.
- `workflow_id`: `coupled-local-torsions.v1`.
- `global_reflection_even`: explicit Boolean, usually false for an asymmetric TS.
- `candidates`: exactly one functional form fixed before validation.
- `observation_mask`: Boolean array with the same shape as
  `observations_E_G_H`: energy, two gradients, then H11, H12, H22. Only observed
  entries enter the fit. Every held-out energy must be observed.
- Existing required fields include `sample_budget`, `validation_indices`,
  `max_validation_error_cm`, `coordinates_radian`, `feature_scales_radian`,
  `reference_hessian_cm_per_rad2`, and explicit radian/cm^-1 units.

The result records the request fingerprint, policy fingerprint, validation,
observed derivative counts, coordinate labels and the fitted potential artifact.
`fit_validated` certifies the declared energy gate only. The result explicitly
marks the nuclear-motion spectrum as not computed at this stage. Sparse angular
coverage is not evidence of accuracy over the entire torus; the DVR domain and
its populated regions require their own checks. No electronic backend is called
by this workflow. Different electronic backends can supply consistent source
artifacts through the existing acquisition tools.

## Information content before acquisition

`matrix_dvr.periodic_hermite.audit_periodic_design` checks the training
observation matrix before selecting a finite acquisition plan. It reports the
unobserved coefficient directions. Given explicit candidate coordinates, it
scores their energy response in those directions without using any candidate
energy. A rectangular arrangement of mixed angles can leave a mixed term
unobserved even when energies and both torques are available at every corner.
Reference curvatures alone do not necessarily resolve that term.

The returned proposal does not authorize acquisition. Each additional source
configuration requires approval within the finite budget rule. Completing the
matrix rank identifies coefficients; the independently reserved energies must
still pass the declared accuracy gate.

KeyMaker results include this training-only check as `design_audit`. The
optional request field `design_candidate_coordinates_radian` supplies explicit
coordinates to score analytically; it never triggers electronic evaluations.

For an interaction correction to independently frozen one-coordinate sections,
the existing `fit_periodic_hermite_kernel` owner also accepts
`pure_interaction=True`. Its covariance is the product of one-coordinate
covariances anchored to zero at the origin. The correction therefore vanishes
identically on each section, including derivatives tangent to that section.
Mixed torques remain available for fitting. Homogeneous reference constraints
already implied by this restriction are retained algebraically without a
singular equality solve. This algebraic property does not qualify a molecular
potential or its spectrum; independent energy checks remain necessary.

## Molecular application status

OH + CH3OH, C–H transition state: local C–O torsion and OH orientation at
revDSD-PBEP86-D3(BJ)/jun-cc-pVTZ. All six approved mixed optimizations are
converged. The joint potential remains unqualified on the independent controls;
no validated joint spectrum or rate calculation is available.
