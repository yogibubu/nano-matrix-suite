# ORACLE GF Fortran Backend

This directory contains the fixed-form Fortran77 Wilson-GF reference.

- `reference_backend/gf_core.f` contains the reference kernel.
- The Python `oracle_gf.harmonic.solve_wilson_gf` path mirrors the same
  symmetric Wilson-GF construction.

Change the reference only together with the corresponding Python path and its
numerical-equivalence tests.
