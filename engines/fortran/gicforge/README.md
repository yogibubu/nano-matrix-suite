# ORACLE GICForge Fortran Backend

This directory contains the strict Fortran77 GICForge reference used to verify
the MATRIX implementation.

`reference_backend/` contains the complete fixed-form GICForge source set.
It is built with:

```sh
./compile_reference
```

The wrapper writes `build/gicforge_reference` and keeps build logs under
`build/`. This backend is the executable identity target for the frozen `#GIC`
contract.

`frag_tric_bmat.f` is the first shared fragment-coordinate library. It mirrors
the native Python GICForge definitions for:

- `FC_DIST`: fragment-center / fragment-center distance;
- `FCA_DIST`: fragment-center / atom distance;
- `FTRANS`: Cartesian component of a fragment-center displacement;
- `FROT`: TRIC/geomeTRIC-style exponential-map rotation component between two
  fragment local frames.

It also mirrors the Python non-redundant reduction contract:

- `ORCGSPC` classifies the same special protected primitive families used by
  Python (`FRAG_DISTANCE`, `FRAG_CENTER_ATOM_DISTANCE`, `FRAG_TRANSLATION`,
  `FRAG_ORIENTATION`, `CENTER_ATOM_DISTANCE`);
- `ORCGSEL` performs the same protected-first modified Gram-Schmidt rank
  selection used by `oracle_gicforge.definition`;
- `ORCGLCB` builds a frozen GIC B row as the linear combination of primitive B
  rows stored in `COEFFS=`.

`reference_backend/gic_type_symmetry.f` is the strict Fortran77 reference for the
local GIC symmetrizer imported into Python. Both paths use the same policy:
group one-term coordinates only inside homogeneous type blocks, write the first
coordinate as a normalized symmetric sum, and write the remaining coordinates as
normalized adjacent differences. ORACLE serializes that transformation in
`#GIC/[FROZEN_GICS]` as primitive coefficients so Python and Fortran downstream
tools can build the same B rows. Symmetry labels are part of the frozen
contract: symmetrized coordinate names begin with their assigned irrep and the
header records the total-symmetric active subset used by optimizers and
least-squares fits.

`reference_backend/mkcyc.f`, `reference_backend/mksalc.f` and
`reference_backend/gicprune.f` are the strict Fortran77 reference for ring
coordinate construction, cyclic SALCs, fused-ring butterfly coordinates and
block-local pruning. ORACLE-native Python now exposes the corresponding family
names `CYCLIC_BEND`, `CYCLIC_TORSION`, `CONDENSED_RING_TORSION` and
`BUTTERFLY`; these are ordinary rank coordinates, but they must remain separate
homogeneous blocks and must not be collapsed into generic bend/torsion families.
Ordinary umbrella coordinates use the Gaussian convention
`U(center,plane1,plane2,out_of_plane_atom)`. The same ordering and sign are
used by the Python and Fortran analytic Wilson rows. The default ring chart is
the balanced triangular-flap model. In the explicit `RINGU` compatibility
mode, the ordered torsional stencil `D(a,b,c,d)` defines
`U(b,a,d,c)` and the `N-3` Fourier combinations are built from those local
out-of-plane primitives. Conversion to improper `D` primitives occurs only
while writing a commercial Gaussian 16 input.
`RINGH` selects Cyclic Height-Averaged Ring Modes (CHARM).  For each
canonically ordered cycle it forms balanced averages of signed Gaussian `H`
heights and projects out cyclic wavenumbers zero and one, leaving exactly
`N-3` rows.  `H=-R sin(U)` supplies analytic first and second Cartesian
derivatives.  The generic cycle fallback uses shortest alternate graph paths,
so rings larger than eight and fused, spiro or bridged graphs follow the same
code path; the compiled maximum ring size is a configurable capacity.

`reference_backend/symm.f` is the reference source for point-group
families and operation builders. ORACLE keeps its classifier families aligned
with the Python character/projector layer for `Cn`, `Cnv`, `Cnh`, `Dn` and
`Dnh`; `Dnd` is covered through the same `D_n + sigma_d D_n`
operation construction. Python now has matrix-classified projector character
tests for `Td`, `Oh` and `Ih`, and the strict Fortran77 source now exposes
`OPS_I`/`OPS_IH` builders for the icosahedral groups. Python projector tests
now include selected `RPck` ring-puckering sources and verify that derived
`QPck`/`PhiP` Gaussian labels remain attached after symmetrization.

`matrix_engines.run_gicforge_reference` is the executable parity harness for this
vendored backend. It writes normalized `provin` and lowercase `xyzin` files,
runs `build/gicforge_reference`, parses `provout` and `bmat.out`, and lets tests
compare final GIC ranks, ring-puckering labels and Wilson-B row spaces against
ORACLE-native GICForge. The harness writes eight-decimal XYZ coordinates because
the fixed-form parser is unstable with longer decimal tokens.

Construction, symmetrization and B evaluation are intentionally separate.
Fortran optimizers should read the frozen primitive/GIC coefficient table once,
then call `ORCGLCB` at each geometry iteration to combine the current primitive
B rows into the current frozen GIC B matrix.

The `FROT` B row is analytic: derivatives are propagated through the centroid,
local frame, relative rotation matrix, quaternion and exponential-map
small-rotation limit. It is intended to be called from the imported legacy
`MkBNew` path instead of adding another local derivative implementation.

`local_equiv.f` is the shared Fortran77 local-equivalence kernel for the new
SMITH stretch/angle SALC policy.  It provides:

- `ORCLBND`: endpoint-equivalence and length classes for bond stretches;
- `ORCLLIG`: local ligand classes around one coordination center;
- `ORCLTPL`: local high-coordination template recognition for coordination
  5-9 using the same cosine-pattern criterion and ambiguity margin as Python;
- `ORCLSALC`: A1-first canonical Helmert coefficients, independent of the
  Cartesian orientation and of degenerate eigensolver gauges;
- `ORCLRING`: color-preserving rotations and reflections of a ring domain;
- `ORCLGRP`: a human-readable local pseudogroup and confidence label.

The vendored `reference_backend/` sources are the reference baseline. The
MATRIX build calls this kernel explicitly at the generation boundary:
`dina25.f` classifies primitive stretches with `ORCLBND`, `mksalc.f` uses
`ORCLLIG` before local stretching SALCs, and `symang.f` uses `ORCLLIG`/`ORCLTPL`
before angle construction.  `LOCSALC` uses the same deterministic coefficient
contract as Python for center-local stretches and angles, uses per-ring stretch
domains and the existing Fourier closure for ring bends/torsions, and emits
`LOCAL_SALC` records in `provout`.  `LOCSVD` remains available for comparison;
non-equivalent ligand classes are never mixed in either path.
Named templates are optional: every coordination above four falls back to the
general ligand-class construction when no template exists, the fit is outside
threshold, or two templates are ambiguous.  The bundled executable is compiled
for coordination up to 32 and no longer contains the former CN 10 local-array
limit.
