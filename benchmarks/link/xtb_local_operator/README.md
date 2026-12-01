# Local xTB initial Hessian and coordinate transforms

Opt in with `--initial-hessian-pair-tolerance 1e-4 --step-model lbfgs`.
The tolerance bounds the omitted **raw Cartesian** pair-tail operator in
Eh/bohr². It is not a bound on ANC-conditioned or transformed SH. The exact
all-pair xTB ddvopt/D2/ANC implementation remains unchanged when no tolerance
is supplied; the full small-system charts remain available with `dense-rfo`.

ORACLE builds R/A/L/D and local D2 blocks, then removes rigid motions using
six atomwise translation/rotation fields. Only a 6-by-3N block is
orthonormalized; there is no displaced-distance pair comparison. Linear
molecules have five rigid directions, isolated atoms three. Non-rigid
fragment translations/rotations are not removed individually. Hlow=0.01 and
the upper cap=5 use atomic Hessian units. A bounded extremal solve determines
the damping; bounded high-mode corrections implement the upper cap. This
analytic rigid-space treatment is not literally xTB's ANC mode selection.

SMITH's sparse redundant chart evaluates the real R/A/L/D primitive values
and CSR Jacobian with compiled kernels. Right-preconditioned rectangular
LSMR applies the maps, with original-equation residual refinement and a
shared total budget of 128 iterations. Its preconditioner uses a sparse
local Cartesian Gram matrix, equilibrated bounded-fill ILU and sparse
triangular solves. The Gram matrix is not used as the equation being solved:
doing so loses precision for very soft collective directions. Regularization
changes only the preconditioner, never the original map. The transpose of
the right preconditioner is applied explicitly, preserving gradient duality.
Nonlinear back-transformation also avoids dense B, B+, a metric, or a full
Cartesian basis.
Cartesian gradients outside the representable tangent and exhausted solve
budgets raise errors. Successful individual solves do not prove global rank.

For larger systems ORACLE obtains the lowest conditioned eigenvalue through
preconditioned shift-invert Lanczos. A Gershgorin bound on the sparse D2
blocks, combined with positive semidefinite B.T K B, places the shift below
the spectrum. Inner inversions use bounded sparse-preconditioned GMRES;
both inner residuals and the final eigenpair residual are checked. This
avoids the stalled unpreconditioned search without storing a full modal basis.

LINK's bounded modal route retains at most 12 Ritz vectors (Davidson search
space at most 96), alongside **all** remaining projected Cartesian
directions. It is modal preconditioning plus L-BFGS, not a full normal-mode
basis. SYCART consumes the same projected Cartesian source, retaining its
existing matrix-free RFO/L-BFGS step policy. For redundant variables the seed
inverse is pulled back as B Hx^-1 B.T; the singular redundant Hessian is never
inverted as a full matrix. SONIC consumes the Cartesian source by congruence.

## Reproducible diagnostics

Run `benchmark.py audit --input prepared.xyzin --output NEW_DIRECTORY` for
bounded exact comparisons after conditioning and after each transformation.
The spectral, diagonal and scaled-entry errors are separate. The default
audit threshold is 0.1%; exceeding it is reported, never hidden by falling
back to the exact reference in production.

`benchmark.py optimize --input prepared.xyzin --output NEW_DIRECTORY` runs
the four variants with TBLite/GFN2-xTB and identical geometry-seed stopping
criteria. TBLite/OpenMP/BLAS parallelism is controlled with
`--backend-workers N`, while coordinate algebra is controlled independently
with `--coordinate-workers N` (`1 <= N <= 8` for both settings). The latter is propagated as
`MATRIX_COORDINATE_THREADS` to the compiled primitive/Jacobian assembly and CSR
operator kernels. The campaign driver defaults to eight calculator workers and
eight coordinate workers and can additionally execute independent molecular
cases with `--jobs`; the three levels must be chosen together to avoid host
oversubscription. `--backend-workers` is an upper bound: the resident TBLite
session uses one worker below 128 atoms, up to four from 128 atoms, and the
full requested width only for sufficiently large Linux jobs. This measured
crossover avoids making inexpensive electronic steps slower through OpenMP
launch and reduction overhead; requested and effective widths are both stored
in the execution record.

`benchmark.py scaling --output NEW_DIRECTORY` measures
raw assembly/action, conditioning, Davidson and redundant maps on synthetic
fixed-density chains. These are operator diagnostics, not molecular
optimization benchmarks. Output directories must be new. Source digests
include untracked Python modules as well as tracked files.

## Remaining limits

Local pair assembly requires bounded spatial density/primitive degree at a
fixed tolerance. Sparse solves and spectral searches have fixed budgets but
are not guaranteed to converge on arbitrary geometries. The upper clipping
rank can also exceed its budget. Those failures are explicit. Symmetry-group
size must remain bounded; continuous-group SYCART is not yet enabled here.
Thus these implementations do **not** certify universal end-to-end linear
scaling or exact equality to xTB ANC. No dense or all-pair fallback is used in
the local production route. The small-system audit is deliberately dense.

The formerly failed fixed-density chains now complete the tested sequence
through 4096 atoms. This removes the observed stalls, not every possible
conditioning limitation for arbitrary topologies or system sizes.
