# Capture PES: constrained function regularization proposal

Status: implementation and remote verification authorized by the user
with “procedi pure” on 14 December 2026. Frozen data, functions and gates remain unchanged.
Date: 14 December 2026.

## Observed defect and scope of inference

The executed global Gaussian fit already penalizes its RKHS norm. It is not
unregularized. However, energy/gradient accuracy competes with that penalty
in a soft least-squares objective, and the prescribed radial shape conditions
are only tested after fitting. Neither the finite attractive g^4/g^6/g^8
functions nor a C2 switch imposes the shape of the complete fitted field.
The pooled reference fails training, exclusion and radial shape tests.
These observations identify a missing optimization constraint; they do not
prove it is the only cause of failed exclusion accuracy.

Do not change the physical model, coordinates, acquired data, symmetry, charge
sites, parameter grids, qualification thresholds or exclusion definitions.
Preserve the successful canonical CH3OH model. Do not start a new family sweep.

## Proposed single revision

Write the same finite field as V_theta=V_fixed+Phi*theta. Physical amplitudes
and global residual coefficients remain joint variables. The fixed Gaussian
kernel lengths and exponential exponents are still those already specified.
Derivatives act on the complete expression, including window factors and
coordinate Jacobians.

Replace the soft accuracy trade-off by a constrained smoothest-field problem:

    minimize   J_old(theta) + J_bend(V_theta)
    subject to |L_a V_theta - y_a| <= tau_a for every retained observation,
               p >= p_min,
               s(R)*dV_theta/dR >= m(R) on the previously declared ray intervals.

J_old is the existing RKHS/physical regularized quadratic objective with the
already fixed coefficients; its accuracy term becomes redundant as a gate
but retains its original weighting inside the admissible tube. tau_E is
1e-4 Eh and tau_G is 1e-4 Eh/bohr. Use the archived signs and margins only;
do not assume every approach is monotone or remove supported wells/barriers.
A constraint inconsistent with acquired E/G is reported, not silently changed.

J_bend penalizes changes in the complete field's directional slopes, not the
size of individual coefficients. Its discrete form is ||D_bend theta+b_bend||^2.
For radial acquired rays, assemble divided differences of dV/dR on the
existing radial audit grid, with interval-length quadrature weights. Include
all terms from V_fixed. Scale R by the acquired ray span and V by 1e-4 Eh,
so the penalty is dimensionless. This approximates the integral of the squared
second derivative in the normalized radial coordinate. A constant slope has
zero bending penalty. Compute the penalty on V_total, including its switches;
penalizing a pre-switch component misses the transition's contributions.

Keep the original RKHS norm to control angular variation with the same
symmetry-respecting kernel metric. A radial bending penalty is not claimed
to control every angular stationary point. It is an explicit additional
control of the measured radial defect, not a certificate over all poses.
No independently estimated local Hessians or new electronic curvatures enter.

All observations, objective rows, coefficient bounds and sampled derivative
constraints are linear in theta. The quadratic objective is positive
semidefinite. Thus the finite problem is convex. This establishes the nature
of the optimization, not its feasibility or success on omitted data.

## Feasibility before another production cascade

First check the archived units, derivative signs, source identity and
compatibility of pointwise accuracy tubes with shape priors at acquired
nodes. Then solve the same constrained problem with a single slack t:

    minimize t, t >= 0,
    |L_a V_theta-y_a| <= t*tau_a,
    with the physical bounds and original shape conditions unchanged.

A verified t>1 means this fixed representation and these constraints cannot
meet the requested gates. A solver failure is not an infeasibility proof.
Do not automatically acquire points, relax thresholds, enlarge the basis or
alter priors. If t<=1, solve the smoothness problem within the original tubes.
For each excluded configuration/ray, rebuild only from the retained data;
no excluded E/G enters feasibility or regularization.

## Continuous shape versus sampled shape

Moving the old sampled sign conditions into the solve prevents violating
those conditions at their constraint points. It does not alone forbid a
narrow extremum between them. Retain the existing midpoint, dense-ray,
Brent and slack-minimum audits. Any failed or unresolved interval rejects
the field. Do not describe finite scans as a global monotonicity proof.
A genuine interval certificate for the Gaussian field is an additional
implementation task; no such certificate is currently available in the
reused owners. Bernstein coefficient certificates from spline literature
cannot be attributed to this Gaussian basis without changing representation.

## Reuse and required extension

Reuse gaussian_power_exp_features, pair_radial_design, native virtual sites,
FragmentAngularGramChart, radial_angular_jets, ResidualJets and
residual_covariance. Reuse the exact saved radial geometries, signs/margins,
force validator and exclusion/checkpoint machinery. ScanCurve already uses
minimum-jerk or monotone-C2 constructions in its own supported setting;
those local properties do not extend automatically to a blended molecular PES.

The existing global NNLS elimination does not enforce general linear
inequalities on the complete field. It must not be presented as a constrained
QP solver. Assembly of bending rows and a qualified constrained solver are
implemented in `matrix_kinetics.capture_constrained_global` under that authorization. Do not use
HiGHS or drop small coefficients. Specify and verify numerical scaling,
primal feasibility and KKT residuals before a molecular fit is launched.

## Acceptance and stop

Use all acquired points and the approved configuration/ray exclusion tests.
All original numerical and electronic gates remain mandatory. Validate actual
serialized energy and forces against matrix rows. Only pass the CH3OH
reference before transferring an unchanged procedure to H2S and CN.
Do not fit all candidates before the feasibility/solver/reference checks.
Failure is an explicit outcome, not a reason to start a new unscheduled sweep.

This proposal does not claim that regularization alone supplies information
missing from the existing observations or guarantees exclusion accuracy.

## Supporting literature

Fujioka and Kano, Optimal Smoothing Spline Surfaces with Constraints on
Derivatives, CDC-ECC 2011: derivative constraints and quadratic smoothing
objectives can be treated together as convex optimization. Their continuous
spline-region certificates are specific to their spline basis, not the
Gaussian field retained here.
https://skoge.folk.ntnu.no/prost/proceedings/cdc-ecc-2011/data/papers/0795.pdf

## Executable settings, frozen before the molecular run

Reuse SciPy SLSQP, already used in the existing capture owners: one LP phase
(minimize the common tube slack), then one quadratic smoothing phase if
feasible. Both have a finite cap of 500 iterations and ftol=1e-12; no fallback
solver or budget increase. Preserve the existing 24 (b, radial length, angular
length, RKHS ridge) combinations and order. The first numerical failure stops
the cascade, rather than trying another representation. A first successful
smoothed field stops the candidate cascade for physical/force/shape audit
before exclusion refits or transfer to another molecule.

Use the saved Cholesky of A=Kbar+lambda I as an invertible coordinate map:
residual coefficients = W/t_cov * L^-T v. Physical increments use their
existing data-column scales. This changes neither basis nor objective.
All Gaussian columns, including small entries, are retained. The physical
floor is incorporated in the fixed field, and nonnegative increments are
optimized. Derivative constraints are scaled by the same 1e-4 energy/slope
unit. SLSQP rows are divided by their largest coefficient, with positive
row scales retained to transport dual multipliers back. No nonzero is pruned.

Check normalized primal violations <=1e-8 (1e-12 in the underlying gate units),
projected KKT <=1e-8, dual nonnegativity <=1e-8 and normalized complementarity
<=1e-8 independently of the optimizer's success flag. A floating-point
infeasibility diagnosis additionally requires a dual lower bound above one
and dual stationarity verified at 1e-10. It is not an exact-arithmetic proof.

The bending quadrature for each existing ray uses its acquired nodes plus
the existing 257-point radial grid, no new QM. With span S and deltaR_i, the
penalty row is S^(3/2)/(1e-4*sqrt(deltaR_i)) times the difference of adjacent
dV/dR rows. Include the same difference of the fixed field in the RHS.
The original 2049-point root/slack audit remains a required post-fit check.
Numerical row checks are not a continuous-domain shape certificate.

The remote runner saves each solver iteration and its current variables,
all assembled arrays, result multipliers and source/owner/driver hashes.
No failed or unaudited field is released to VRC or MD.
