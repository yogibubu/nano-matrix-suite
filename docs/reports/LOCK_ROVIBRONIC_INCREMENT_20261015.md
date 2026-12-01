# LOCK rovibronic implementation increment

## Delivered capabilities

1. **Public CH3O interoperability.** The CALPGM adapter retains the aggregate
   `nn` spin quantum number and writes `matrix.lock.calpgm_fit_result.v1`.
   The frozen 371 GHz blind split gives 0.047703 MHz training RMS and 2.385872
   MHz validation RMS. This is an external SPFIT compatibility result.
2. **Common contracted observables.** Hyperfine matrices and Cartesian dipole
   operators are carried in the LAM, electronic, electron-spin, and rotation
   product space. Intensities use the mixed variational eigenvectors.
3. **Production molecular symmetry.** Finite non-Abelian projectors reduce the
   variational blocks, attach nuclear-spin statistical weights, and filter
   dipole components by exact direct products.
4. **Factorized solver.** Eleven Kronecker terms replace the full matrix for
   truncated large blocks. The compiled kernel agrees with dense action to
   9.4e-10 MHz in the recorded benchmark. At dimension 512, factor construction
   is 273 times faster and requires 18.6 times less stored matrix data. Dense
   BLAS remains faster for one matvec at these small benchmark sizes.
5. **Reproducibility.** Public examples, schemas, tests, benchmark JSON, and the
   JCP manuscript and Supporting Information describe the same interfaces and
   current scientific boundary.

## Native boundary

LOCK now owns the common variational LAM/electronic/spin/rotation solve,
contracted observables, symmetry, and iterative numerical path. The native
CALPGM tensor engine constructs all 38 effective matrices used by the published
CH3O SPFIT model. Its spin replacement is general over every `TYP < 80`, the
declared spin quantum numbers and one or two spin identifiers. The recorded
CALPGM fit remains labeled as external until native block assembly and line
assignment produce a line-by-line spectral comparison.

## Product and comparison boundary

WMS-Rot is retained as the reduced browser edition for rapid rigid/semi-rigid
rotation and lightweight fitting. LOCK is the complete installed MATRIX
edition. Numerical qualification will compare overlapping limits with
SPFIT/SPCAT, XIAM, ERHAM, BELGI/RAM36, PGOPHER and TROVE. Every comparison must
state whether it tests a file adapter, an external backend, an identical native
operator set, or a complete fit; these levels of evidence are not interchangeable.
