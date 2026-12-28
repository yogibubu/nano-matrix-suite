# Reuse of native Ritz vectors in damped response

## Numerical scope

The optional preconditioner reuses the already computed native TDA Ritz
vectors. It changes only the approximate inverse supplied to the existing
SciPy GMRES solver. The physical response still contains the complete native
TDA operator, both frequency branches and all three Cartesian right-hand
sides. Acceptance uses the original, unpreconditioned relative residual at
1e-9; no root, oscillator strength or response component is removed.

For orthonormal Ritz columns U and their approximate energies E, the inverse
approximation is

    M(z) = Q (D + z)^-1 Q + U (E + z)^-1 U^H,  Q = I - U U^H.

The original orbital diagonal D remains in the complementary space. Approximate
Ritz vectors affect iteration counts, not the converged response. The damping
and real frequency enter the same complex shifts as the original equations.

## Existing capabilities and missing operation

The numerical owner `matrix_numerics.sternheimer.DeflatedResponseSolver`
already combines spectral and diagonal preconditioning. It also physically
projects a selected degenerate cluster out of a real-energy Sternheimer
equation. Reusing that projection for a complex optical response would change
the physical problem. The new `spectral_diagonal_inverse` helper in the same
owner retains the entire right-hand side and supports complex shifts.

`matrix_pyscf.tda_operator` supplies the unchanged native action and existing
root acquisition. `matrix_pyscf.damped_response` already owns GMRES and the
explicit residual gate. The TRINITY import re-exports this owner. The contact
benchmark already preserves SCF fingerprints, native Ritz vectors and their
products. Its only additional operation is restoring those qualified vectors
for preconditioning; native X coefficients are multiplied by sqrt(2) to recover
unit-normalized columns. No new eigensolver or Krylov algorithm is introduced.

## Verification

Unit controls compare the inverse with an explicit projector expression, check
the native normalization, reject mismatched SCF checkpoints, and verify both
frequency branches against exact full-space solutions with approximate Ritz
vectors. A synthetic near-resonance test also checks reduced iteration counts.

The molecular benchmark is `tools/benchmarks/verify_pyscf_ritz_preconditioning.py`.
It restores the completed CAM-B3LYP pyridine reference, builds and caches its
complete native TDA matrix, and compares diagonal and spectral preconditioning
with the saved native tensor. It performs zero SCF cycles. Molecular accuracy
and measured iteration counts are recorded separately from the synthetic
iteration test. Large molecule--metal systems retain matrix-free products.

The Oracle control passes on the full 5943-dimensional CAM-B3LYP pyridine
operator at 514.5 nm and damping 0.0037 hartree. The diagonal and spectral
preconditioners agree to 2.96e-13 in relative tensor norm; agreement with the
saved native reference is 3.06e-13. The largest spectral-solver residual is
1.22e-10. Iterations decrease from 81 to 79 and operator calls from 98 to 97.
This isolated, off-resonance example demonstrates numerical equivalence and
only a modest iteration reduction; it is not evidence of a large contact
calculation speedup. All 42 relevant unit/regression controls pass.

The initial 2775-second control includes constructing the complete reference
matrix. Repeating the control with the cached matrix and final source takes
32 seconds, with zero SCF cycles. Both records accompany this note.

A separate runtime audit found oversubscription on Oracle and automatic
selection of the old Barcelona kernel by the bundled PySCF BLAS on an AMD
EPYC processor supporting AVX2. A matched 304-by-69312-by-304 product takes
0.432 seconds automatically and 0.202 seconds with OPENBLAS_CORETYPE=Haswell,
with relative difference 2.01e-16. This is a kernel timing control, not an
end-to-end molecular speedup. The execution setting belongs to the validated
host profile, not to the portable scientific response API. Installed libraries
and physical parameters remain unchanged. Production concurrency must respect
the measured machine load rather than count logical processors as free cores.

The contact runner now honors the positive integer `OMP_NUM_THREADS` allocation
instead of unconditionally overriding it with 24 threads. It retains 24 only
when no allocation was supplied. The assigned count accompanies the response
start and final records. The Oracle integration control confirms that an
allocation of 12 results in 12 native OpenMP threads before any electronic work;
the validated AVX2 kernel is also identified in that record. This control is
distinct from a completed molecule--metal response. Active points retain their
existing in-memory thread settings; reducing their concurrency requires
pausing/resuming those processes, not pretending their runtime was changed.
