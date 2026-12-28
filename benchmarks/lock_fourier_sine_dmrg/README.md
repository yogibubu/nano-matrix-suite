# Same-field methyl/skeletal DMRG control

The resident TRINITY `solve_vibrational_dmrg` is reused without adding an
eigensolver to LOCK. The existing registry, Fourier--sine weak-form owner,
TRINITY vibrational/contracted/iterative DMRG owners and their tests were
inspected before this control. The three-factor matrix solver is not applicable
to this two-coordinate problem. The general complex tensor solver is applicable.

`replay.py` takes the archived LOCK surface NPZ and an output directory. It
requires Oracle or MAC-STUDIO and never acquires electronic points. The surface
SHA-256 is recorded in `comparison.json`. Quadrature is reduced to one methyl
cell only after the resident exact-translation validation. Each sector keeps
39 Fourier times 25 sine functions, with the same metric and scalar field.

Both solvers see the same 975-dimensional Hermitian matrix. The benchmark uses
quimb 1.15.0 for its dense-to-MPO conversion and TRINITY for rank-controlled
DMRG, with independent residuals against the uncompressed matrix. It does not
establish a matrix-free surface-to-MPO production path or compare the full
192-state rotational contraction. Checkpoints stay on Oracle.

## Verified result (Oracle, 26 November 2026)

All three ground states converge. Energy differences from the direct full
solution are -0.265, -0.216 and +0.108 Hz. The A/E gap is 7.709197188 MHz
versus 7.709197139 MHz, differing by 0.049 Hz. Independent residuals are below
2.5e-11 cm^-1. The final MPS bond is 25, the full two-site Schmidt rank;
rank 16 already gives sub-Hz energy accuracy but fails the requested residual.

For three sectors the direct ground-only solve takes 0.493 s (sum of three
sector medians, three measurements each). A complete direct eigensystem takes
3.089 s in the original assembly run. DMRG takes 12.125 s plus 0.631 s for
MPO conversion, one execution, with 16 requested BLAS threads. Assembly is
common and excluded. This two-site problem favors the direct solver.

## General changes and regression

The control exposed reversed ket/bra physical legs in the quimb DMRG boundary
for complex Hermitian operators. TRINITY now exchanges these legs for its local
solver and retains the original operator for action/residual evaluation. Complex
checkpoints carry a new convention fingerprint; incompatible checkpoints are
rejected rather than resumed as valid states. Real operator checkpoints retain
their signature. Ground and targeted excited complex-state tests cover the fix.

The local Krylov dimension is configurable (default 20, formerly the backend
value 4); this avoids local ARPACK exhaustion on this Fourier problem. These
are general TRINITY changes, not molecular exceptions. Remote verification:
8 tests passed, including independent complex-state energies and residuals.
