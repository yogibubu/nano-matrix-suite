# Recover the remaining constraints at the saved capture checkpoint

Status: explicitly approved on 14 December 2026: “Sì, correggi solo le coordinate”.
The preceding joint-coordinate continuation was stopped at cumulative iteration
695 with complete checkpoints preserved. The same LP resumes from those saved
coefficients in translated coordinates. No alternative fitting family is used.

## Measured failure mechanism

On the resumed LP, the joint data whitening is well conditioned, but the
physical inequalities are represented by rows with maximum coefficients
between 1.67e9 and 3.51e11 after the common variable scaling. The solver divides
every constraint row by its largest coefficient. At cumulative iteration 682,
the minimum physical increment is -0.001268525142222643, whereas the largest
normalized violation among physical rows is only 2.4624017530546634e-14.
SLSQP uses ftol=1e-12; the original acceptance gate remains 1e-8. Thus a small
normalized constraint violation does not imply the required original-coordinate
physical feasibility. The source electronic data are not implicated by this
diagnostic. The full read-only report is retained with the remote checkpoint.

## Exact proposed coordinate replacement

Use the existing native SLSQP constrained LP and the saved reduced matrices;
replace only the joint coordinate map by increments around the source
checkpoint x0. Let x=x0+delta, with the original residual represented as

    D delta - (y-D x0).

The radial inequalities become

    S delta >= b-S x0-epsilon_shape.

The physical amplitudes satisfy the identical bounds

    delta[:physical_count] >= -x0[:physical_count].

Supply these bounds as native scipy.optimize.Bounds to SLSQP, already used in
matrix_kinetics.capture_constrained_global, rather than as SVD-mixed linear
rows. All remaining increments are free. The first auxiliary variable t is
nonnegative and the objective remains minimize t, exactly as in the original
feasibility LP. Energy/gradient inequalities remain -t <= D x-y <= t. No
coefficient is clipped in an exported field. Adding a lower bound increment
exactly cancels its original negative coefficient at that bound.

The translation avoids a large initial coefficient norm (about 3.21e7) while
keeping the physical bounds explicit. It does not preserve the all-column
orthogonal data condition number: the saved D has condition about 7.21e8.
That tradeoff must be measured and not hidden. This proposal is an equivalent
coordinate formulation, not a claim that convergence is guaranteed.

## Frozen quantities and verification

Do not change source data, functions, rank, regularization, optimizer family,
ftol, user-approved E/G gates (1.5e-4), radial allowance (5e-11), numerical
qualification gates or the cumulative budget. Reuse the canonical reference.
Test original-versus-translated objective/constraint equivalence, warm-start
reconstruction and exact physical bound recovery on synthetic cases on Mac
Studio before molecular use. Verify all constraints on reconstructed x, then
the serialized PES, shape and exclusion tests before any release. Preserve
all previous checkpoints. Do not start smoothing or another family merely
because a native success flag is returned.

The user approved implementation and execution. All 34 numerical regression
checks passed on verified Mac Studio hardware before molecular launch. They
cover LP residual/objective equivalence, large checkpoint reconstruction,
explicit-bound recovery, exact quadratic equivalence and original-coordinate
qualification. The existing generic SLSQP owner now accepts explicit native
lower bounds for its bounded prefix; its default zero-bound behavior is
unchanged.

For the subsequent unchanged quadratic stage, write x=x0+delta and use the
same regularized H, with linear term H x0+c. The removed constant is
x0^T H x0/2+c^T x0; the minimizer is unchanged. Translate all inequalities
and native physical bounds as above. Recheck KKT and primal feasibility in
original coordinates. The former full-coordinate whitening is not used by
this approved translated path; this tradeoff is recorded in its metadata.
The original objective weights, diagonal shift and 500-iteration quadratic
stage cap remain unchanged.

Execution root:
`/Users/vincenzobarone/CodexRuns/bane-checkpoint-native-bounds-20261214`.
The cumulative feasibility cap remains 2500; 695 iterations are consumed and
1805 remain. A separately frozen checkpoint diagnostic evaluates the native
scalar PES and dense shape/force checks while the same LP continues; it does
not release a candidate or change fitting/selection.


The translated LP recovered the physical bounds immediately. Its checkpoint
was preserved at cumulative feasibility iteration 718; no auxiliary LP
optimality is claimed. The previously explicitly approved direct quadratic
route (user: “Esegui il fit quadratico diretto”) then resumed those same
coefficients with the approved translated/native-bound coordinates. This is
not a new objective or solver. The former direct SLSQP QP consumed one
iteration; the driver deducts it from the original 500-iteration QP cap,
leaving 499. The code records prior and total iterations explicitly instead
of resetting this cap. The BVLS experiment is not used as a coefficient source.

Direct-QP runtime:
`/Users/vincenzobarone/CodexRuns/bane-checkpoint-native-qp-20261214`.


## Approved block conditioning of the same checkpoint coordinates

Status: explicitly approved on 14 December 2026: “Sì, applica la trasformazione a blocchi”.
The translated/native-bound QP retains H condition 67108865. Partition the
same already regularized H as [[P,C],[C^T,K]], with the physical prefix first.
Using the existing Cholesky/solve operations, form B=K^-1 C^T and
S=P-C B; let Dp=diag(1/sqrt(diag(S))) and R^T R=K. Define

    delta_physical = Dp z_physical
    delta_residual = R^-1 z_residual - B Dp z_physical.

This invertible block map leaves physical bounds native and separable:
z_physical >= -x0_physical/diag(Dp). The transformed Hessian is exactly
block_diag(Dp S Dp, I), and its linear term is T^T(H x0+c). Transform every
linear inequality by the same T; do not remove rows or change right-hand
sides. The constant removed by translating at x0 is unchanged. The SLSQP
owner, its objective normalization and all ftol/qualification gates remain
unchanged. No QM, basis, coefficient count or regularization is changed.

A read-only calculation on the saved molecular H gives physical block
eigenvalues 0.8727420489479027 to 1.4146524346511882, hence complete block
condition 1.6209284706249258. These are algebraic values, not a convergence
or molecular PES qualification result. Test exact objective/constraint
transport, native bound reconstruction and original KKT before any use.
Preserve checkpoints and deduct all previous iterations from the same cap.
The implemented map retains the complete computed T^T H T, including small
off-block floating-point entries: the ideal block form is a diagnostic only.
Physical coefficients are reconstructed as scale*(z-lower_bound), the same
affine coordinate relation evaluated without cancellation at zero; there is
no clipping of exported coefficients. Original-coordinate KKT and every
scientific gate remain mandatory.

All 38 numerical regression tests passed on verified Mac Studio hardware.
A preflight on the unchanged molecular matrix measured actual transformed
condition 1.6209284706251839 and ideal-block roundoff defect 2.701841896992268e-7.
The preceding direct QP checkpoint was preserved after 209 iterations plus
one earlier iteration: cumulative 210 of the original 500, leaving 290.
`--resume-smoothing` reads saved coefficients and iteration provenance, rejects
counter resets and preserves the exact acceptance-policy fingerprint.

Runtime root:
`/Users/vincenzobarone/CodexRuns/bane-checkpoint-block-20261214`.
No alternate fitting family, new QM point or relaxed qualification is introduced.


## Approved common unit after block conditioning

Status: explicitly approved on 14 December 2026: “Sì, applica solo l’unità comune”. The actual block
Hessian has infinity norm 1.7937638210629447, but its linear term has norm
2239552.3710506298. The unchanged generic SLSQP owner divides its objective
by the larger norm. Its resulting Hessian eigenvalues are only
3.8969486055754895e-7 to 6.316674943340421e-7, although its condition is 1.62.
SLSQP's initial unit quadratic metric therefore has a large absolute scale
mismatch. A good condition number alone did not remove this mismatch.

The proposed exact common coordinate unit is

    u=max(1, ||g_block||_inf / ||H_block||_inf), z=u*w.

Multiply T and physical scales by u, H_block by u^2 and g_block by u.
Apply the same map to every inequality and native physical bound. The generic
SLSQP owner and its objective normalization remain unchanged. After its
existing normalization, the quadratic magnitude is order one, with exactly
the same condition number. The measured proposed unit is 1248521.3185554834.
This is the same common-unit principle already used for the feasibility LP,
now applied to the approved block map. It is not a changed fit objective or
weight. All original-coordinate tests, fit/shape gates and cumulative budgets
remain unchanged. Preserve and resume the current checkpoint; no restart from
an earlier or worse field. The unit is implemented only under the explicit
`--common-coordinate-unit` flag together with the approved block map. The
solver objective-normalization code remains unchanged. The unit is recomputed
from the checkpoint gradient and Hessian, never tuned to validation errors.

All 41 regression tests passed on verified Mac Studio hardware, including
full objective/constraint transport, normalized curvature magnitude, native
zero-bound reconstruction and original-coordinate qualification. The preceding
block run was preserved after 35 iterations, for cumulative 245 of 500 QP
iterations. The current restart has exactly 255 remaining.

Runtime:
`/Users/vincenzobarone/CodexRuns/bane-checkpoint-block-units-20261214`.
The final PES, shape and exclusion qualification remains mandatory; improved
conditioning or a test-suite pass alone does not demonstrate QM-point economy.
