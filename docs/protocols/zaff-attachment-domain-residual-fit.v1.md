# Joint fitting of attachment-domain ZAFF fields

ORACLE and SMITH provide the attachment contacts, their geometry, symmetry and
relative-fragment coordinates. The kinetic owner assigns every geometry to one
disjoint contact domain. That assignment and its deterministic boundary rule
remain unchanged by fitting the potential.

The energy is

\[
V=V_c+\sum_d w_d\Delta V_d,\qquad w_d\geq0,\quad\sum_dw_d=1.
\]

The common field is counted once. Each independently parametrized local field
is a residual relative to that common field. Smooth overlap in the potential
does not imply overlapping integration domains or an additional flux factor.
The switches are obtained from the existing normalized contact scores,
`w = softmax(-score / width)`. The width is stated explicitly. Symmetry-related
contacts require covariant weights and correspondingly equivalent local models.
No new attachment points are inferred by the fitter.

## Differentiation and fitting

The fitted observations are the energy of the completed sum and its derivative:

\[
\nabla V=\nabla V_c+\sum_d(w_d\nabla\Delta V_d+\Delta V_d\nabla w_d),
\]
\[
\nabla^2V=\nabla^2V_c+\sum_d\left[w_d\nabla^2\Delta V_d
+\Delta V_d\nabla^2w_d+\nabla w_d\otimes\nabla\Delta V_d
+\nabla\Delta V_d\otimes\nabla w_d\right].
\]

The residual fields are optimized together, including switch derivatives.
Fitting independent energies and blending their forces afterwards is not this
procedure. Existing native ZAFF bases can be combined using
`partitioned_observation_design`; the nonnegative separable solver retains its
usual coefficient constraints. The neural residual fitter accepts the same
partition values and derivatives and supports resuming existing model states.
Positive bounded multipliers retain the signs of the analytic components.

`joint_capture_fit.fit_joint_common_local` refits shared physical parameters
and local corrections in the same objective. Nonnegative native coefficients
are eliminated at each nonlinear step, including their active-set response in
the parameter Jacobian. A parameter-dependent native basis includes the
derivatives of its local multipliers. Initial column scales, charge constraints
and normalization use retained configurations only. Entire excluded
configurations remain outside the objective. Both trust-region least squares
and column-equilibrated bounded minimization use this same residual.

An independent directional difference checks the complete residual Jacobian
before optimization. Near an active penalty boundary, two consecutive step
sizes must satisfy the declared derivative tolerance; a single favorable step
does not qualify the derivative. Reports retain the checks, optimizer status
and bound-projected gradient. Increasing neural capacity can preserve all
previous predictions by adding units with zero output weights.

A correction fitted along one orientation is not automatically a common
isotropic radial correction. Test its transfer to other orientations before
adding it globally. Refitting local residuals while freezing an inaccurate
common attraction does not implement a joint fit of the common field.

A gradient-enhanced Gaussian-kernel residual is also available for comparing
local interpolation with the native functional bases. Its metric respects the
supplied descriptor permutation group. Local amplitudes include the partition
and a declared radial envelope. Optional reference subtraction preserves the
specified curve and its tangential derivative. A correction to an already
inaccurate curve must be fitted separately and declared explicitly.

## Numerical and physical checks

- Check energy, gradient and Hessian switch terms by independent finite
  coordinate displacements, including boundaries between contacts.
- Reuse retained observations and electronic checkpoints; acquire no QM data
  within the fitting routines. Choose regularization and model size without
  optimizing the excluded observations.
- Remove a complete configuration, including all its derivatives, for each
  configuration-exclusion check. A previously fitted common field that used
  those configurations must be declared; this check then concerns only the
  added residual and is not independent validation of the complete PES.
- Report the originally excluded configurations separately. Repeatedly
  inspecting their errors does not make them a blind final validation set.
- Retain the declared samplewise energy and force thresholds. Positive weights,
  smooth derivatives, bounded neural multipliers and a divergent repulsive core
  do not prove absence of extra finite-range wells. Check stationary points,
  dissociation and reference curves before production use.
- Integrate each physical flux domain once with the existing native measure.
  GA, MC or MD exploration densities do not replace that measure.

Every new fitted field initially has `physical_field_qualified = false`.
Electronic acquisition still requires its own explicitly authorized finite
KeyMaker plan. Numerical tests of the composition are not molecular qualification.

## Reusing observations reserved for checks

Changing the role of a saved check requires explicit user authorization, bound
to the original acquisition request and the specific promoted identifiers.
`append_reused_capture_points.py` appends a new data version, checks electronic
and calibration fingerprints, and retains every original exclusion. Other
observations in the same check stay excluded. An appended training duplicate
of an original excluded geometry is rejected. Calibration and fragment-force
subtraction use the existing owners, including the mixing-parameter chain rule.
Nearby checks then assess local interpolation; their proximity is recorded.

`prepare_directional_gradient_check.py` defaults to training-selected checks.
Its explicit excluded-validation option prepares validation-only calculations,
with a separate exact KeyMaker launch authorization. It does not promote them.
Supplied physical directional frames must match the fitted E/G observations;
their fingerprints and the electronic stability implementation are recorded.

## Acceptance on the actual flux support

Passing excluded E/G checks and selected radial paths does not qualify the
complete angular support of a capture integral. Before production, use
`CanonicalVRC.check_surface_support` with the declared lower-energy criterion
and its source, preserving every exposed facet. The routine evaluates the
unchanged PES on normalized angular samples, records each violation and reuses
the normal potential-identity cache. Empty internal facets are not missing
physical support. This finite check can reject a field; it is not a proof of
global absence of extra stationary points.

A failed check blocks production reporting. Do not clip energies, remove
failed facets, relax the E/G criteria or label a diagnostic estimate as a
qualified rate. Correct the field and rerun both the observations and the
surface-support test. Field-only shape constraints are not electronic targets.
`FrozenCaptureInteraction` supplies the scalar-only evaluation path, checked
against the complete E/G evaluator before quadrature. Its immutable identity
includes site maps, shared components, partition weights and local models.

Canonical and energy/J-resolved capture rates remain distinct. Independent
production scrambles follow pilot surface selection. Resolved counts are
convolved with internal spectra before coupling to the existing master
equation. Product-specific rates also require consistent inner-channel fluxes,
common absolute energy references and competition with return to reactants.
