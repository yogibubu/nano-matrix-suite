# Joint capture preconditioning v1

Authorized by the user's further request to improve conditioning and then
accuracy. Continue the same reduced problem; retain its 1605 kernel modes,
32 physical variables, data, objective weights, shape conditions and gates.

The preceding kernel-only reduction left the combined physical/residual data
matrix at condition 7.21e8. Precondition the complete matrix, not only its
kernel subblock. Use the existing native rank certificate, require all reduced
variables to remain resolved, and take a thin SVD D=U S V^T. With x=V S^-1 z,
the data design becomes orthonormal. This is invertible: no additional terms
or data are removed. Physical nonnegativity becomes explicit linear
inequalities on z, never discarded or replaced by nonnegativity of z.

Resume from the exact latest reduced checkpoint. Preserve the 500-iteration
feasibility cap across the coordinate change; the stopped iteration is 370,
leaving at most 130. The LP objective min t and all original inequalities
are unchanged. Check primal feasibility and KKT in both coordinate systems.

If feasible, keep the already approved quadratic objective and its existing
precision-defined diagonal shift. Complete the square and whiten with its
Cholesky factor. Translate to the unconstrained quadratic center and scale
coordinates by a common scalar so the solved Hessian is identity. These are
invertible coordinate and common objective-scale changes; no new fit weight
or model is introduced. Transport every inequality, multiplier and physical
bound consistently. Verify original-coordinate KKT as well as the whitened
solve, then use the same actual PES/force, shape and exclusion checks.

A failed solve does not establish mathematical infeasibility. No expanded
rank, changed gate, new kernel, new electronic point or solver fallback is
authorized by this continuation.

## General interface

The numerical owner receives matrices, the number of bounded physical
variables and the checkpoint; it contains no molecular names, atom counts,
fragment dimensions or special cases. The CLI requires explicit case and
candidate identifiers and reads physical-term counts and the finite budget
from the fingerprinted problem metadata. A missing/mismatched dimension is
an error, never a case-specific fallback. There are no system-specific CLI
defaults. The same energy/gradient normalization, native spectral policy,
coordinate maps, numerical gates and stopping rules apply across systems.

The first CH3OH numerical continuation was launched with the preceding
fixed-case CLI snapshot, preserved on the remote host and in commit
5d1aeb234. The generic CLI changes dispatch and metadata handling only;
no numerical formula or executed molecular calculation is changed.

Each generic continuation writes a saved-problem manifest binding its immutable
matrix file, rank metadata and finite iteration cap by SHA-256. It preserves
the cumulative iteration number. Read-only inspection is available even when
the budget is exhausted and does not create another numerical calculation.

## Authorized direct constrained fit

The approved additional 2000 feasibility iterations have not been launched.
A direct route to the same constrained quadratic objective is prepared as
`--direct-constrained-fit`: it bypasses auxiliary min(t), not the E/G or shape
constraints. It uses the same implemented SLSQP quadratic whitening, with
all original inequalities, physical bounds and final numerical qualifications.
The existing 500-iteration smoothing cap remains unchanged. The user explicitly authorized molecular execution on 14 December 2026
with “Esegui il fit quadratico diretto”.

A synthetic test from an infeasible initial point converged in two iterations,
with original-coordinate projected KKT 1.67e-16 and primal violation 3.11e-15.
That is a test of the route, not a prediction of molecular iteration count.

## Common variable units in the same feasibility LP

To complete the approved preconditioning, normalize the magnitude of all LP
decision coordinates by one common unit, gamma=max(1, norm(z_start)). Here
z_start includes both the common slack and the complete orthogonal data
coordinates at the preserved checkpoint. No error-based parameter search is
performed. If original variables are v=Cz, set z=gamma*u; use inequalities
A*gamma*C*u>=b and minimize u_t. This differs from min(v_t) only by a common
positive objective factor. Rank, condition numbers, all physical bounds and
the entire feasible set are unchanged. Restore original dual multipliers as
lambda_original=gamma*lambda_solver and verify original-coordinate KKT.
Progress/checkpoints report the slack in its original units. The cumulative
2500-iteration cap remains unchanged across the checkpoint move.

This completes magnitude equilibration in addition to spectral whitening;
it does not introduce another field, optimizer or regularization weight.
The large-magnitude synthetic regression passes original-coordinate checks
in three iterations (the unnormalized reference needed twenty and did not
pass all numerical checks). All 22 tests pass on the verified compute host.
