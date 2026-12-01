# LOCK five-point scientific increment

Date: 2026-10-17

## 1. CALPGM selected-K operators

LOCK now implements the `NOFC` selected-K convention from the CALPGM
`DIRCOS` construction.  The implementation covers ordinary and
quasi-diagonal Fourier branches, uses the effective ket sign of the Fourier
provider, and applies the parity-dependent target
`2 K_selected - (Delta K mod 2)`.  It is available in both uncoupled and
F-coupled native paths and does not require a rho vector.

## 2. Sparse coupled-F diagonalization

The coupled-F compiler now builds a Hermitian CSR matrix directly in the
working basis, projects it with the sparse GETQQ transform, and removes
cross-symmetry elements before ARPACK.  Exact sparse diagonals and a pure
matrix-free action remain available.  For the CH3O F=12, dimension-800 test
with 32 roots, a warm solve takes about 0.56 s on the development machine;
the earlier pure matrix-free path took about 16.1 s.  The spectrum differs
from dense diagonalization by at most 8.7e-8 MHz.

## 3. Multichannel Born-Huang accounting

Nearest-site channel overlaps now produce gauge-covariant positive
retained-space defects, `I-S S^H` and `I-S^H S`, weighted by the physical
metric.  These defects diagnose the Born-Huang contribution already present
in the positive edge-flux Hamiltonian and are not added a second time.
Reassembly accepts source and target geometric scalar potentials and adds
their difference.  The malonaldehyde 9360-dimensional qualification retains
the source levels to 9.5e-11 cm-1, is invariant to local channel phases, and
records the accounting explicitly in its JSON artifact.

## 4. Non-torsional tunnelling catalog

The local-channel path now retains rotational eigenvectors, contracts a
body-fixed dipole surface, evaluates reduced line strengths with Wigner
direction-cosine matrices, applies thermal populations, and matches measured
lines through a constrained global one-to-one assignment.  Exact finite-group
labels can be carried by the same blocks through `LAMRotationSymmetry`.

The available Mizukami-Habershon-Tew malonaldehyde PES contains energies,
gradients, and Hessians but no dipole-moment surface.  The code therefore does
not invent empirical dipoles.  Absolute malonaldehyde intensities remain a
data task: supply a symmetry-covariant DMS on the existing grid, then the new
catalog path runs without molecule-specific code.

## 5. Multi-LAM and non-Abelian qualification

The production solver was exercised on a two-coordinate periodic DVR with
the full non-Abelian S3 action.  Character projectors recover the A1 and
two-dimensional E isotypic spaces in the coupled solver.  This uses the
general finite-group representation interface, so neither the group name nor
a molecule-specific multiplication rule enters the solver.

## Verification

- 63 focused LOCK tests passed.
- The two-LAM non-Abelian production test passed.
- The CALPGM general validation covered 794 tensor cases, all 80 operator
  types, and 970 CH3O lines with zero failures.
- The malonaldehyde end-to-end validation passed 9/9 checks after regeneration.
- `git diff --check` reported no whitespace errors.
