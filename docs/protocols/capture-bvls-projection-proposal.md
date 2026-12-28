# Direct solution of the same regularized capture QP through native BVLS

Status: molecular execution explicitly authorized by the user on
14 December 2026: “Sì, risolvi lo stesso problema con BVLS”. The SLSQP
checkpoint is preserved before preparing the identical saved QP.

## Reason and exact equivalence

After the existing quadratic whitening the complete fitting problem is

    minimize ||z||²/2, subject to A z >= b.

Lawson--Hanson least-distance programming (LDP) rewrites it as one NNLS:

    E = [A^T; b^T], f = [0;1], minimize ||E lambda-f||², lambda>=0.

Here A,b may first be scaled by positive row factors. For a converged NNLS
solution define delta=1-b^T lambda. If delta>0, recover

    z=A^T lambda/delta, dual=lambda/delta.

NNLS optimality implies primal feasibility and complementary slackness of
the original QP; verify both independently. If delta is at the floating-point
recovery limit, do not manufacture a primal result. Report the normalized
Farkas direction as evidence, not an exact-arithmetic proof.

This is the standard LDP construction, not a new potential or fitted residual:
https://netlib.org/lawson-hanson/all (subroutine LDP).

## Reuse and scope

Use `scipy.optimize.lsq_linear(method='bvls')`, already used by
`matrix_numerics.variable_projection`, `matrix_numerics.trust_region` and
`matrix_architect.capture_gaussian_fit`. The only new code is the algebraic
LDP adapter and its original-coordinate qualification. Use native BVLS tol
1e-13 and a finite cap of 500 iterations for this direct solve.

Preserve the complete saved QP objective, its existing regularization,
whitening, functions, rank, electronic data, physical bounds and all 5374
inequalities. No HiGHS and no coefficient pruning. No new QM or parameter
sweep. Positive column equilibration is undone in the recovered dual weights.

Check the same original-coordinate primal, dual, KKT and complementarity
gates, then the actual serialized scalar PES, energy/projected-gradient
maxima, radial shape, force identities and exclusion tests. No candidate
is released by an NNLS success flag alone.

## Synthetic qualification on verified Mac Studio hardware

The prepared adapter passed four cases: positive bounds, coefficients as
small as 1e-12, 120 redundant inequalities, and incompatible inequalities.
Feasible examples were solved with 0--4 BVLS iterations and original QP
KKT/primal errors below 1e-8. This does not predict the molecular iteration
count. The exact reports and prepared code are committed for review before
any molecular use.

## Executable owner and configuration

`capture_joint_preconditioning.prepare_smoothing_coordinates` constructs the
single shared regularized QP for SLSQP and BVLS; original-coordinate recovery
and checks are shared as well. `capture_bvls_projection.least_distance_bvls`
is the generic LDP adapter. All 29 numerical/regression tests passed on Mac Studio.

The preparation and original-coordinate qualification use one BLAS thread,
retaining the previous matrix construction. The native BVLS least-squares
solve uses eight BLAS threads on verified Mac Studio hardware, via the
already installed threadpoolctl 3.6.0. No new dependency was installed.
Both the prepared QP and the bounded linear problem are saved before solving;
the complete NNLS weights are saved before primal recovery and validation.


## Acceptance policy v2 and continuation qualification

The user explicitly changed the energy and projected-gradient maximum-error
bands to 1.5e-4 in their respective atomic units, and the radial derivative
slack to 5e-11 Eh/angstrom. The executable configuration is
`capture-fit-acceptance-v2.json`. The observation normalization remains 1e-4:
objective weights, regularization, rank and all source observations are
unchanged. Numerical KKT/primal and force-identity gates and root-count caps
remain unchanged. Configuration and whole-ray exclusion tests remain required.
No general reduction of QM points is demonstrated by the present fit.

Saved NNLS weights can resume the same native SciPy BVLS algorithm; its private
warm-start signature is checked and cold/warm equivalence is tested. A native
relative-cost termination is not convergence unless the NNLS optimality and
original QP gates pass. The wrapper resumes such a termination from the same
weights within the remaining iteration budget. The internal NNLS accuracy is
bounded by the unchanged primal tolerance through the exact LDP slack identity;
this does not loosen a scientific or numerical acceptance gate. Every native
call and its actual iteration count is recorded. SciPy's BVLS iteration count
includes initialization work outside its main-loop max_iter: the final
continuation requested 213 iterations and reported 215, giving 502 total with
the preceding 287. No additional continuation was launched.

The molecular result fails qualification. Details, thresholds and preserved
checkpoint locations are recorded in
`../reports/bane_bvls_acceptance_v2_20261214/README.md`.
