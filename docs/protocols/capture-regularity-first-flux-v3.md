# Capture PES: regularity first, then one-percent flux accuracy

## Authorization and current state

On 14 December 2026 the user requires a regular PES before improving its fit,
accuracy concentrated in the regions determining the flux, and a 1% flux
criterion. These scientific priorities are approved and recorded in
`capture-fit-acceptance-v3.json`. The user explicitly approved the complete model and finite production plan
below on 14 December 2026. The previous global QP is stopped
at cumulative iteration 257/500; its complete checkpoint is preserved. No new
QM is authorized. The first regularity-stage fits have completed on Mac Studio;
flux accuracy remains unvalidated. See the dated regularity-stage report.

## Why the preceding approach is rejected

The frozen CH3OH + OH reference passes all 316 source configurations and the
Cartesian force identity check. The current global representation instead
has twelve derivative sign changes on a reference-monotone ray, dense radial
slack down to -4.90e-5 Eh/angstrom and a Cartesian finite-difference discrepancy
of 3.90e-5 Eh/bohr against the unchanged 1e-7 gate. Its sum of absolute kernel
energy contributions reaches 4.49e6 Eh, versus 26.84 Eh in the reference.
Improving the condition of a coefficient-space Hessian did not remove this
physical-field cancellation or control between-node shape. The audit is in
`../reports/bane_whole_problem_audit_20261214/`.

## A. Construct a regular field with few physical coefficients

Use the existing Gaussian charge field and a small set of orientation-local
radial functions, one for each acquired pivot-pair radial path, modulo exact
molecular symmetry. Do not assign an independent local model to every QM
configuration. The number of radial paths determines the parameter count:
4L nonnegative amplitudes for L paths, rather than a global kernel coefficient
for every energy/gradient observation.

    V(X) = V_Gaussian_charges(X) + sum_l p_l(Omega(X)) u_l(r_l(X))
    u_l(r) = A_l exp[-b(r-K R0_l)]
             - C4_l [R0_l g(r)]^4 - C6_l [R0_l g(r)]^6
             - C8_l [R0_l g(r)]^8
    g(r) = erf(beta r)/r

A_l,C4_l,C6_l,C8_l are nonnegative. beta=0.5/angstrom and K=0.85 retain the
approved values. R0_l is the qualified sum of parent-atom van der Waals radii;
K changes only the repulsive reference. Charges, Gaussian widths, virtual-site
recipes and initial pivots remain fixed. Molecular symmetry is imposed exactly.
All site-position and partition derivatives enter the same scalar energy.

The partition p_l is the existing positive normalized Gaussian partition,
using `gram_orientation_points` to remove radial attenuation. Its weights
therefore depend on orientation, not COM separation at fixed COM direction.
An off-center pivot-axis path can change COM direction and hence these weights;
dense checks of the assembled scalar field remain mandatory. Use acquired path orientations as centers. Freeze a common geometric
coverage width h=max_i min_l d(Omega_i,Omega_l) on the existing geometries;
if this is zero use half the smallest nonzero center separation, or unit
width when all orientations coincide. This geometry-only rule is the same
for every system; no energy or control residual chooses centers or width.
Weights are normalized together and do not duplicate the common electrostatics.

First fit acquired radial paths. Use the existing positive-amplitude linear
solve and, where needed, the existing SLSQP owner on this small coefficient
vector for physical radial-shape inequalities. The only exponent candidates
are the already declared b=2,3,4/angstrom. Keep native column scaling and the
fixed 1e-4 ridge on scaled amplitudes. Shape is imposed at its physical zero
or margin; 5e-11 is a numerical acceptance allowance, not a negative slope
target to be subtracted from every shape constraint.

A candidate must pass regularity before any flux-directed refinement:
conservative energy/gradients (the frozen Cartesian steps 2e-5 and 1e-5 bohr,
1e-7 gate), exact rigid-motion/symmetry tests, correct asymptotes, repulsive
inner behavior, and the unchanged dense radial/root/tangency checks. Preserve
physical stationary points specified by the frozen radial evidence; do not
remove genuine minima. Check interfaces and exposed surface support using
native BANE owners. Sampled checks are reported as sampled checks, not a
proof of global monotonicity. An irregular candidate is rejected regardless
of energy/gradient fit error.

## B. Improve accuracy only after regularity passes

Locate the variational bottleneck using the existing native VRC integrands
and frozen integration settings. Importance comes from the actual kinetic
measure and domain partition near candidate bottleneck surfaces, not from
counts of GA/MD configurations or from Boltzmann factors pooled over all R.
Keep inner regions regular even when they contribute negligibly to VRC flux.

Project native positive flux contributions onto the existing QM geometries
with a positive normalized geometry partition that includes radial position.
This importance-assignment partition is distinct from the radial-free
partition used to assemble the PES. Normalize weights to mean one. These
are training-importance weights; they are not quadrature weights for the
irregular QM point set and do not by themselves certify the true QM flux.

Use a joint energy/gradient loss in thermal units, schematically

    sum_T sum_i w_i(T) [ (Delta V_i/kBT)^2
                       + sum_a (a0 Delta G_ia/kBT)^2 ] + native ridge.

The tangent frames use the native physical metric. No percentage of V or G
is taken at their zeros. All source labels remain intact. Absolute E/G
errors everywhere are reported, but the old uniform 1.5e-4 gate no longer
selects/rejects a field outside the flux-relevant region.

Refine the same 4L coefficients with those weights while retaining the
regularity constraints. Do not introduce the preceding large global Gaussian
residual. Reuse `LocalAnalyticRadialInteraction`, `pair_radial_design`,
`gaussian_power_exp_features`, `LocalHermiteSurface.partition` and the existing
linear/SLSQP owners. The needed implementation is a generic adapter extending
the existing local radial owner to the already implemented Gaussian powers,
qualified R0 values, mapped sites and weighted observations. No case-name
branches, new force-field engine or new optimizer is proposed.

Production fitting is finite: three radial candidates and one flux-weighted
refinement of the selected regular candidate; at most 60 SLSQP iterations per
call and 240 total per case. This is within the 243 iterations still available
for the stopped CH3OH QP. Existing independent exclusion refits are a separately
recorded finite validation workload, never a reason to expand this production
budget. No automatic exponent/width/kernel grid expansion, repeated budget
increase, new center cascade or QM acquisition is allowed.

## C. Acceptance on the observable

For positive reference flux, compare candidate and reference on common MC
points, retaining native geometric weights, exposed domains and internal-state
convolution. Use independent production scrambles after the pilot used for
training importance. Reuse the frozen integration settings and report sampling
uncertainty separately. A conservative operational check is

    (abs(Delta F) + 2 SE_paired(Delta F)) / F_reference <= 0.01.

Also report the signed relative difference and both flux standard errors;
2 SE is an operational uncertainty allowance, not an exact coverage theorem.
Check the variational minimum and its neighboring competing surfaces, so a
spurious shifted minimum cannot pass a single-surface comparison. In resolved
E,J calculations use thermally weighted absolute differences normalized by
the total reference flux; do not demand percentages of negligible/zero cells.

The reference must be identified and qualified for the stated comparison.
Matching a fitted reference or agreement among exclusion models establishes
conditional model stability, not an absolute QM-flux error certificate.
`stratified_flux_residual_correction` can provide a finite-pool QM correction
only when its independent sampling/inclusion assumptions actually hold;
legacy deterministic controls must not be relabelled as random controls.

Repeat the existing complete-configuration/symmetry-orbit and whole-ray
exclusions, rebuilding every label-dependent fitted component from retained
labels. No held-out label enters its fit or selection. Report the resulting
flux sensitivity. Stop if regularity or 1% cannot be established within the
fixed data and budget; do not recover acceptance by loosening a gate.

## Reused kinetic owners and publication condition

`vrc_adaptive.canonical_flux_function` supplies the positive canonical
integrand; `vrc_resolved` supplies resolved, variational and thermal observables.
`capture_acquisition.select_flux_disagreement_batch` already defines normalized
weighted flux disagreement, but new QM selection is disabled here.
`LocalHermiteSurface.partition` and the mapped-site engines supply conservative
weights/site derivatives. No search density is substituted for a flux measure.

A general QM-point reduction may be claimed only after the same automatic
workflow passes regularity and flux validation on the different systems.
No current conditioning result, optimizer flag or single-system fit establishes
that claim. Hardware/code versions, source hashes and every budget remain in
the execution manifest.
