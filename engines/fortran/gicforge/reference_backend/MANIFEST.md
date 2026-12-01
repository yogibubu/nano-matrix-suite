# GICForge Fortran Reference

This directory contains the strict Fortran77 GICForge backend used to compare
the Python and Fortran implementations against one frozen GIC contract.
MATRIX-specific Fortran kernels live one directory above this one.

## Imported Runtime Files

- `dina25.f`: main GICForge driver.
- `coord.f`: Cartesian/Z-matrix reader and connectivity setup.
- `mkprim.f`: primitive generation and B-matrix routines.
- `mkcyc.f`: ring and puckering coordinate generation.
- `mksalc.f`: local SALC/GNIC construction helpers.
- `gicprune.f`: pruning and block packing.
- `gic_type_symmetry.f`: type-local GIC symmetry helpers.
- `locsvd.f`: local SVD/Jacobi helper.
- `pcsgeo.f`: internal-to-Cartesian reconstruction helpers.
- `entors.f`, `symang.f`, `tools1.f`, `tools2.f`, `symm.f`: support kernels.

## Imported Data And Reference Files

- `gicforge_keywords`
- `masses.txt`
- `bondout.f`
- `cycdat.f`
- `rd_xyz.f`
- `symdih.f`

The active MATRIX build wrapper is `../compile_reference`.
