# Finite flux-guided acquisition for capture potentials

## Aim

Increase angular coverage where uncertainty in the interaction potential changes
the calculated flux. The accurate one-dimensional electronic calibration, the
analytic asymptotes, the fragment geometries and the ORACLE/SMITH attachment
definitions are retained. No existing electronic record is recomputed.

This protocol adds a selector and a validation estimator. It does not alter the
registered electronic acquisition gateway or authorize an electronic launch.

## Fixed computational budget

For the present two-domain CH3OH + OH case, the proposed next batch has eight
energy/gradient records: two adaptive fit points and two random validation
points per attachment domain. There are no new optimizations, Hessians,
populations or high-level radial curves. The proposed electronic settings remain
MC-PDFT tBP86/cc-pVDZ with the existing active-space and electronic-stability
owners, on a verified compute host. At most two jobs use four threads and 16 GB
each. The exact coordinates, methods, checkpoint parents, code hashes and
resources require the usual KeyMaker plan approval before launch.

Eight is a ceiling for this batch, not a guarantee of convergence. No automatic
extension follows a failed check.

## Selection

1. Reuse the native VRC surface family and scrambled orientation quadrature.
   Each configuration has exactly one attachment-domain owner. Exploration
   with GA, MC or MD may supply candidate configurations; the flux weights
   retain the physical quadrature measure of the kinetic integration owner.
2. Evaluate a small committee of fixed, physically constrained potentials on
   the same configurations, energy/angular-momentum bins or temperatures, and
   random streams. Models share the one-dimensional reference and asymptotes.
   A shared continuous PES is used across the attachment domains.
3. Supply weighted pointwise flux contributions F[m,i,b] to
   `select_flux_disagreement_batch`. The acquisition score is

       score[i] = max_b std_m(F[m,i,b]) / sum_j mean_m(F[m,j,b]).

   The active flux bins and quadrature settings are fixed before selection.
   Changing units independently in a bin does not change this relative score.
4. Select two fit points per domain, with a separation criterion evaluated by
   the existing native coordinate-distance owner. No symmetry perception or
   manual pivot assignment is introduced by the selector.
5. Once the fit subset is fixed, draw two validation points uniformly without
   replacement from each remaining domain. These draws cannot influence the
   fit-point selection. Record their inclusion probabilities and random seed.
6. Freeze the eight coordinates and their data roles in the electronic plan.
   The original excluded configurations remain diagnostics and do not enter
   the new fit. Their repeated inspection during development is documented;
   they are not presented as a blind final validation set.

## Fit and independent flux correction

Use the four new training records with the previously retained records. Keep
all four new validation energies and gradients outside fitting, normalization,
model-size selection and stopping choices made during training.

For one fixed quadrature pool, let s_i be a weighted surrogate contribution and
q_i its QM counterpart. With K the adaptively acquired fit subset, C_d the
random controls and N_d the size of the remaining population in domain d,
`stratified_flux_residual_correction` evaluates

    Phi_QM_hat = sum_i s_i + sum_(i in K) (q_i-s_i)
                 + sum_d N_d mean_(i in C_d) (q_i-s_i).

Conditional on the fixed pool and fitted potential, the final term is an
unbiased estimate of the remaining residual total. Its sampling variance is

    sum_d N_d^2 (1 - |C_d|/N_d) sample_variance_d / |C_d|.

This uncertainty describes the random QM subset. Outer quadrature error is
estimated separately using the existing independently scrambled quadrature
replicates. It is not replaced by committee agreement.

## Declared numerical checks

Before launch, record the relevant flux grid and the acceptance tolerances.
The proposed working tolerances are:

- relative committee spread of integrated flux: at most 2%;
- absolute estimated QM correction plus twice its conditional standard error:
  at most 2% of the positive corrected flux;
- twice the native quadrature standard error and the quadrature-level change:
  at most 1% of the positive flux;
- preserved radial reference, symmetry, finite derivatives and physical-shape
  checks of the complete potential.

These are estimated numerical checks, not a deterministic error bound. The
remaining sample energy/force discrepancies are reported explicitly. A failed
condition stops qualification at the fixed batch ceiling; another batch needs
an explicit new plan. The method does not silently substitute the flux checks
for previously reported pointwise tests.

## Current implementation status

The general selector and finite-pool correction estimator are implemented in
`matrix_architect.capture_acquisition`. Synthetic tests establish the fixed
budget, native-distance use, independence of fit selection from validation
randomization, invariance to flux units, exact constant-residual correction,
and unbiasedness over every possible validation subset of a small population.

The molecular candidate pool, committee evaluations and exact eight-point
KeyMaker request have not yet been produced. No electronic job is authorized
or launched by this document.
