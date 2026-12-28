# Reduced, matrix-regularized capture fit v1

Authorized by the user's instruction to regularize the matrix and reduce the
number of terms, 14 December 2026. This amendment supersedes the unreduced
solve, stopped with its current variables preserved. No new QM, changed
source rows, physical functions, kernel parameters or accuracy thresholds.

1. Reuse the complete observation kernel Kbar and existing physical columns.
   Determine the resolved kernel rank with the existing
   `matrix_numerics.linear_algebra.adaptive_singular_spectrum`, default safety
   factor 32, platform cutoff 32*eps*max(shape)*s_max, gap ratio 1000 and its
   square-root-epsilon uncertainty band. No target energies/gradients or
   exclusion errors select this cutoff. Reject a materially indefinite kernel.
2. Retain the positive kernel eigenmodes above that native cutoff. Remove
   whole unresolved directions, not individual small matrix entries. Keep
   every observation and all existing physical amplitudes. Eigenvector signs
   are fixed deterministically. Record retained/removed ranks and the cutoff.
3. Use orthogonal data coordinates: if Kbar=Q Lambda Q^T on the retained
   subspace, residual coefficients are W/t_cov * Q Lambda^-1 a. The data
   block is approximately Q, with its actual evaluator matrix used in the
   optimization. The RKHS penalty is lambda*a^T Lambda^-1*a. Preserve the
   previous physical column normalization and nonnegative increments.
4. Project the saved interrupted solver checkpoint onto this resolved
   subspace. This preserves its resolved component rather than restarting
   the preceding full calculation. Save the exact source checkpoint hash.
5. Keep the approved hard E/G tubes, shape inequalities and full-field radial
   bending penalty. Before smoothing, compute the dimensionless quadratic
   matrix H and add delta I, where
   delta=max(0,sqrt(eps)*lambda_max(H)-lambda_min(H)). This positive Tikhonov
   term bounds the quadratic matrix condition near 1/sqrt(eps). Record the
   shift and condition. The shift is not tuned against fit or omitted data.
6. Reuse the existing SLSQP/phase-one implementation, cap 500 iterations per
   phase, the same numerical tests and the same stop-on-numerical-failure
   rule. No HiGHS and no silent expansion of rank or budget. Treat failed
   feasibility or a failed exclusion test as failure of this fixed version.

Independent kernel terms are reduced; the existing serialized evaluator uses
lifted center/derivative coefficients for compatibility. This does not yet
promise fewer runtime center evaluations. All actual scalar/gradient, shape
and exclusion gates remain mandatory before release.

The initial CH3OH reference check must succeed before H2S or CN transfer.
A numerical near-infeasibility indication is not an exact-arithmetic proof.
