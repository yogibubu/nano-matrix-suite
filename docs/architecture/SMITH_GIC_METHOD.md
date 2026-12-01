# SMITH GIC Method

Date: 2026-07-06

## Scope

This note documents the MATRIX-native generalized internal coordinate method
implemented by SMITH/GICForge. It covers coordinate construction, non-redundant
reduction, B-matrix ownership, semantic coordinate requests and symmetry
policy. The same frozen definition is used by Gaussian export, GF, SEfit,
thermochemistry and anharmonic modules.

SMITH/GICForge is not allowed to rediscover molecular state. It consumes the enriched
`xyzin` container produced upstream:

- geometry from ORACLE import;
- validation status;
- topology, bonds, rings and synthons;
- point-group assignment;
- fragment records;
- interaction-center records for bond midpoints, ring centers and future
  eta-n/contact centers.

The output is a frozen `#GIC` section. Downstream tools must consume that
section and must not regenerate topology, fragments, centers or GIC rows.
SMITH may serialize the result as a Gaussian `ReadAllGIC` block, but Gaussian GIC
syntax is an export target, not the MATRIX coordinate contract.

## Periodicity and barrier seeds

The completed contract contains a `[PERIODIC_COORDINATE_ESTIMATES]` row for
every ordinary torsion and improper dihedral.  For ring puckering it contains
one row only for each derived hyperspherical phase, never for an
endocyclic bend or an individual Cartesian-like `RPck` component. Each
row records the coordinate identifier, family, periodicity, an initial barrier in
both kcal/mol and cm-1, its value at the reference geometry, the central bond
or ordered ring atoms, provenance and
the status `SEED_REQUIRES_HESSIAN_OR_SCAN_VALIDATION`.

For an ordinary torsion, periodicity is the least common multiple of the
largest equivalent substituent classes on the two sides of the central bond.
Equivalence requires the same element and uses the frozen synthon `Zeff`
within 0.035; the discrete signature is the fallback.  The topology-only
barrier seed is 3 kcal/mol for a pure single bond and increases continuously
with its stored pi plus pi-pi index, up to the multiple-bond ceiling.  An
improper dihedral receives a twofold planarity seed.

Two native Fourier `RPck` components of a five-membered ring give one azimuthal
phase. Three components of a six-membered ring give an azimuthal phase and a
second polar phase: `atan2(sqrt(RPck_1^2+RPck_2^2),RPck_3)`. Thus a six-membered
ring has two large-amplitude phase records, not one. The azimuthal topological
periodicity is `N/gcd(N,2)` (five for a five-membered ring and three for a
six-membered ring); the polar chair-inversion phase is twofold and bounded on
`[0,pi]`. Molecular symmetry is stored separately as `SYMMETRY_NUMBER`, so an
oxygen substitution does not incorrectly change the coordinate periodicity
from three to one. The barrier seed combines
ring size, a small-ring strain term and the mean endocyclic pi character. The
record also names its source `RPck` components. Cyclic bends and individual
`RPck` rows carry no periodicity or barrier. `REFERENCE_VALUE_RADIAN` gives the
phase at the geometry used to build the SONICs; an azimuth at zero radial
amplitude is physically indeterminate, but the output uses the executable gauge
convention `REFERENCE_VALUE_RADIAN=0` with
`VALUE_STATUS=GAUGE_FIXED_ZERO_RADIAL_AMPLITUDE`. A phase whose absolute value
is at most `1e-10` rad is likewise written as exactly zero rather than as
floating-point noise. The serialized contract retains radians and also writes
`REFERENCE_VALUE_DEGREE`; the readable SONIC report presents the value in
degrees.

For a six-membered ring, the atom with the highest atomic number (lowest atom
index breaks a tie) fixes the chair gauge. `theta=0 deg` is the chair in which
that priority atom occupies the positive side of the alternating mode and its
opposite atom the negative side; inversion gives `theta=180 deg`. Merely saying
that the priority atom is out of the mean plane is insufficient, because both
opposite atoms are out of plane in a chair. These
numbers initialize searches and force-field/DVR setup; they are not fitted
barriers.  GF, ARCHITECT or an explicit relaxed scan may replace them with a
Hessian- or energy-derived result while retaining the SMITH seed for audit.
The same records are printed in `sonic_coordinates.txt` under `Periodicity and
Barrier Seeds`, immediately after the complete `Coordinate Definitions`/SONIC
description block and before the Cartesian-motion diagnostics.  The readable
output therefore carries the phase definition, periodicity, reference value
and barrier without requiring the user to inspect the serialized `#GIC`
section.

For the reproducible RDKit/MMFF oxane fixture (`C1CCOCC1`, cyclic
`(CH2)5O`, `Cs`), SMITH reports two ring phases. `PhiP0001` has topological
periodicity 3, reference value 15.65088584 deg and molecular symmetry number
1; `PhiP0002` has inversion periodicity 2 and, after applying the oxygen-priority
chair gauge, reference value 176.5470205 deg and symmetry number 1. The
azimuthal value is 15.65088584 deg. Both carry the initial 9 kcal/mol
(3147.7958 cm-1)
topology seed and the explicit requirement for Hessian or scan validation.
This example makes clear that replacing one `CH2` by oxygen lowers the
molecular symmetry without changing the threefold topology of the azimuthal
puckering coordinate.

The Python source of truth for the contract is `matrix_smith.policy`. It
defines backend names, rank method, reduction policy, primitive families,
reduction classes and symmetry source blocks. Strict Fortran77 kernels must
mirror this module rather than introduce independent family names or pruning
rules.

## Primitive Families

Ordinary primitives describe local molecular deformations:

- `STRETCH` / `R`;
- `BEND` / `A`;
- `CYCLIC_BEND` / `A`;
- `LINEAR_BEND` / `L`;
- `TORSION` / `D`;
- `RING_PUCKER_COMPONENT` / `RPCK`, the native `RPck` linear combination of
  endocyclic dihedrals;
- `CYCLIC_TORSION` / `D`, retained as a legacy/parser family but not emitted as
  the normal final ring-puckering coordinate;
- `CONDENSED_RING_TORSION` / `D`;
- `BUTTERFLY` / `D`;
- `OUT_OF_PLANE` / `U`.

Special primitives describe objects that are not ordinary valence graph edges:

- `FRAG_DISTANCE` / `FC_DIST`, the distance between two fragment centers;
- `FRAG_CENTER_ATOM_DISTANCE` / `FCA_DIST`, the distance between a fragment
  center and an atom;
- `FRAG_TRANSLATION` / `FTRANS`, one Cartesian component of a fragment-center
  displacement;
- `FRAG_ORIENTATION` / `FROT`, one exponential-map component of a relative
  fragment orientation;
- `CENTER_ATOM_DISTANCE` / `CENTER_ATOM_DIST`, the distance between an atom and
  a virtual center such as a ring centroid, bond midpoint or eta/contact center;
- `HBOND_DISTANCE` / `R`, a non-covalent H...acceptor distance that is not added
  to the covalent graph and therefore cannot generate pseudo-cycle bends or
  torsions.

Every primitive stored in `#GIC` carries a `CLASS` field. Ordinary primitives
are written as `CLASS=ORDINARY`. Special primitives are written as
`CLASS=SPECIAL_PROTECTED`.

## B Matrix

The Wilson B matrix is evaluated analytically from the frozen `#GIC` section.
Distance, angle and center-distance rows use closed-form derivatives. Fragment
translations use direct centroid derivatives. Fragment orientations use the
relative frame quaternion and its exponential-map components, with the same
small-rotation limit used by the Gaussian symbolic export.
`RPck` rows are analytic linear combinations of the component dihedral B rows.
Gaussian export marks the selected `RPck` components inactive and derives active
`QPck`/`PhiP` functionals from consecutive pairs using the `PrtPckQP` rule.
Before normalization, each endocyclic dihedral coefficient may be multiplied by
a ring-local flexibility factor.  The factor is relative, not absolute: if all
endocyclic bond orders in the ring are equivalent within the default 50 percent
contrast tolerance, the
Fourier vector is unchanged; if some bonds are more rigid than others,
the dihedrals centered on the more rigid bonds are reduced by
\(\sqrt{BO_\mathrm{min}/BO_i}\).  Python and Fortran apply the same rule before
symmetry adaptation and B-matrix evaluation.
The point-group projector treats `RPck` as a homogeneous ring-puckering source
block: operations map the underlying dihedral-term vector, so equivalent
selected `RPck` components can form symmetry-adapted SALCs without mixing with
ordinary torsions, bends or special fragment coordinates.
For `RPck` source spaces of any dimension, SMITH can also verify the operation
representation in the physical B-row subspace. This is a general consistency
rule for ring-puckering coordinates, not a molecule-specific correction:
`RPck` is already a linear combination of redundant endocyclic dihedrals, so a
symmetry operation must map the selected puckering source rows in the same
space used to evaluate the analytic B matrix. When the primitive-space
projector already closes the block, the B-row projector is used
only if it preserves the same irrep sequence. If the primitive projector does
not close but the finite independent B-row source representation does, the
B-row representation can be used to avoid an artificial local-SALC fallback.
If neither representation closes, SMITH stops or records the explicit fallback
rather than inventing a new coordinate family.

This makes the B matrix a shared service. Python and Fortran backends must use
the same mathematical definitions, and downstream programs must call the
GICForge B-matrix API rather than carrying private derivative code.
`audit_gic_b_matrix_derivatives` applies the complete final SONIC chain rule,
including local SALCs and ring composites, and compares every analytic row with
a central Cartesian finite difference on the same angular branch. The release
fixtures include pagodane and indane so that cage/fused-ring, cyclic-bend,
butterfly and puckering rows are checked together rather than only as isolated
primitive formulas.

## Nonlinear SONIC realization

The frozen coordinate contract classifies the geometry needed by the shared
LINK/SENTINEL back-transform. A unit dihedral whose central bond is a bridge in
the ORACLE graph is realized by an exact Rodrigues/exponential-map rotation of
one separated subgraph. Complete `FTRANS`/`FROT` triplets are realized as
finite rigid-fragment motions, with rotations composed on SO(3). Ring edges,
mixed torsional SALCs, `RPCK`, butterfly, out-of-plane and inversion families
are not treated as independent bond rotations; they follow a continuation path.

After every finite predictor, the remaining hard/continuation residual is
solved by damped least squares in a numerical basis `Zs` for the null space of
the protected soft rows: `dx = Zs y`, `(Bh Zs)y ~= rh`. Fixed Cartesian atoms
are removed before the null-space construction. The predictor is reapplied
after each corrector pass, and every accepted trial is evaluated with the full
nonlinear SONIC functions and analytic B matrix. This algorithm is distinct
from the constant-reference-B pseudoinverse used only to draw symmetric motion
diagnostics.

The SONIC motion diagnostic uses this same reference matrix with a constant-B
right inverse. The default is the Euclidean pseudoinverse; an optional
mass-weighted right inverse is `M^-1/2 pinv(B M^-1/2)`. In either metric the
stored mathematical frames are exactly `x0 +/- dx` and satisfy the selected
first-order SONIC displacement. Display amplitude is a separate viewer concern:
each half-vector is normalized to a requested maximum atomic displacement in
angstrom. The v2 manifest records explicit mass provenance, the number of full
ORACLE topology checks, per-coordinate conditioning, amplification,
localization, local-domain/pseudogroup labels and ordered-ring/component
metadata; v1 remains readable. Release tests
generate all 114 pagodane and all 51 indane motions and consume every XYZ and
vector record through the GUI data loader.

Full topology checks for distinct SONIC motions form a deterministic process
pool boundary. `--topology-workers auto|N` controls the pool; automatic mode
keeps sets of at most eight SONICs serial and scales larger sets conservatively
to a maximum of eight processes, while `0` requests every detected processor.
Completion order drives progress and atomic cache checkpoints, whereas final
collection preserves coordinate order. The cache fingerprint includes geometry,
B/right-inverse arrays, topology, atomic numbers and safety settings. The
scientific result, check count and emitted file order are identical to the
serial path. Cancellation terminates the subprocess group but leaves completed
cache records restartable; worker exceptions carry coordinate, frame and attempt
context.
The internal stages of one ORACLE perception are not parallelized because
topology, rings, synthons and aromaticity are ordered dependencies.

The executable Fortran-reference harness compares final Wilson-B row spaces rather
than row indexes. This is deliberate: two non-redundant GIC bases can differ in
individual retained rows while spanning the same vibrational internal-coordinate
space.

## Non-Redundant Reduction

The reduction target is the vibrational rank:

- `3N-6` for nonlinear molecules;
- `3N-5` for linear molecules.

All rank decisions use normalized analytic B rows, a modified Gram-Schmidt
incremental rank basis and a single numerical tolerance. The important
ORACLE-specific rule is the reduction order:

1. User `PROTECT` semantic primitives are tested first.
2. Automatically generated special protected primitives are tested next.
3. Ordinary primitives are used only to complete the rank after the protected
   set has been handled.
4. A protected primitive can be skipped only if its B row is singular or
   linearly dependent on previously accepted protected rows.
5. A protected primitive is never eliminated because an ordinary stretch, bend
   or torsion was accepted earlier.
6. If independent protected primitives alone exceed the vibrational rank,
   GICForge stops with a contract error instead of silently discarding one.

This policy is different from a global SVD or a pure candidate-order greedy
selection. It preserves chemically meaningful inter-fragment, atom-center and
fragment-orientation coordinates even when an ordinary primitive spans a similar
first-order displacement. Ring-specific families are ordinary for rank
purposes but remain separate homogeneous blocks: a cyclic bend, cyclic torsion,
condensed-ring torsion or butterfly coordinate is not relabelled as a generic
bend or torsion before reduction or symmetry adaptation. Python uses the same
MGS selector as the Fortran `ORCGSEL` kernel in
`engines/fortran/gicforge/frag_tric_bmat.f`.

## Semantic Coordinate Front-End

The semantic layer is deliberately not a new Gaussian-style coordinate
language. It is a compact way for a user or a higher-level MATRIX module to
state intent before SMITH resolves the coordinate model.

Semantic statements are stored in an optional `#SMITH_SEMANTIC` section with two
blocks:

```text
SCHEMA smith.semantic.v1
PROTECT {
  oh = DISTANCE(1,2)
  ring = RING_PUCKERING(1,2,3,4,5,6)
}
OBSERVABLE {
  inv_oh = INVERSE_DISTANCE(oh)
  transfer = PROTON_TRANSFER(nh, oh)
}
```

`PROTECT` coordinates participate in rank selection, symmetry handling,
provenance and Gaussian export when they are independent. Supported primitive
requests include `DISTANCE`, `ANGLE`, `TORSION` and `OUT_OF_PLANE`; semantic
requests for ring, fragment, center, interaction and butterfly coordinates are
stored against the corresponding SMITH generator family. A row-equivalent user
`PROTECT` coordinate replaces the automatic primitive in the candidate list and
the substitution is written to `[SEMANTIC_DIAGNOSTICS]`. Duplicate user
protected rows are rejected.

`OBSERVABLE` coordinates never participate in rank selection. They are
functions of named protected or previously derived coordinates and are
evaluated through sparse chain-rule propagation from the frozen B rows. Current
operators include inverse and exponential distances, sine/cosine functions,
linear combinations, polar and elliptic radii, Cremer-Pople-style descriptors
and `PROTON_TRANSFER`, which is stored as the difference of two protected
distance coordinates. Observable arguments must be semantic ids, not raw atom
indices; this preserves stable aliases when a user-protected coordinate
substitutes an automatic primitive.

The frozen `#GIC` header records `SEMANTIC_GRAMMAR` and the contract schema
version. Primitive records can carry `PROVENANCE=USER`,
`SEMANTIC_ID=...` and `SEMANTIC_TYPE=...`. The Fortran control comparison does
not validate Python-only semantic parsing; it validates the resulting
coordinate contract where the same row families exist in both implementations.

## Hydrogen Bonds and Pseudo-Cycles

Hydrogen bonds are chemically important coordinates, but they must remain typed
as non-covalent objects even when they are used to close a construction graph.
In the default special-coordinate model SMITH treats hydrogen bonds as standalone
special distances (`HBOND_DISTANCE`) outside the covalent graph.

For an inter-fragment hydrogen bond, the H...Y distance can be retained as an
additional protected non-covalent coordinate because the fragment coordinate
block already describes the relative rigid-body motion. The H...Y distance does
not create any new angle or torsion candidates.

For an intramolecular hydrogen bond, the H...Y distance is not additive. It
replaces one local valence bend on the covalent path between H and Y. For a
contact D-H...A, SMITH removes the angle H-D-X, where X is the next atom on the
shortest covalent path from the donor D toward the acceptor A, and inserts the
standalone H...A distance instead. This keeps the candidate count and the local
rank balanced while making the non-covalent contact explicit. The replacement
is deterministic and local; if no covalent path exists, the contact is treated
as inter-fragment rather than intramolecular.

In explicit `PSEUDO_BONDS` mode, the same contacts can instead be inserted as
typed pseudo-edges for coordinate construction. SMITH then generates
ordinary valence-coordinate families on the augmented graph. Cycles introduced
by pseudo-edges are not classified as covalent rings and do not generate
puckering source families; their non-covalent provenance remains recorded by
the typed `PSEUDO_BONDS` entries in `#GIC`.
For single-fragment systems, intramolecular bridges use the BDPCS3 H-bond rule
first and a compact polar-contact fallback for glycine-like contact closures.

The `#GIC` header records the policy as:

```text
RANK_METHOD analytic_b_matrix_mgs_greedy
REDUCTION_POLICY SPECIAL_PROTECTED_FIRST_THEN_ORDINARY_ANALYTIC_RANK
```

The frozen `#GIC` section also stores `[REDUCTION_DIAGNOSTICS]` with selected
primitive ids and primitives skipped because their analytic rows were singular
or linearly dependent. Human reports are generated from that frozen diagnostic
state, not by recomputing the reduction.

## Symmetrization

Symmetrization is applied after a valid non-redundant basis exists. It is not a
repair step for a redundant coordinate set. The symmetry layer may combine only
homogeneous source blocks: stretches with stretches, bends with bends,
fragment-orientation coordinates with fragment-orientation coordinates, and so
on. It must not mix unrelated coordinate families just because they share an
irreducible representation.

The production path uses the point-group operations serialized upstream in the
`#SYMMETRY` section. Each operation carries a label, a 3x3 matrix and a
one-based atom permutation. When the selected post-reduction primitives form a
closed homogeneous block under these operations, GICForge builds the primitive
representation matrix for that block, applies the character projector for each
irreducible representation, orthonormalizes the resulting SALCs and writes the
final linear combinations to `[FROZEN_GICS]`. The method is recorded as
`POINT_GROUP_PROJECTOR` with policy
`HOMOGENEOUS_TYPE_BLOCK_POINT_GROUP_PROJECTOR`.

The Python projector character layer preserves the validated label-only behavior
for `Cn`, `Cnv`, `Cnh`, `Dn`, `Dnh`, `Dnd`, `Td`, `Oh`, `I` and `Ih`, including
legacy row order and labels. When the `[SYMMETRY]` block also carries operation
matrices, ORACLE may use matrix-classified rows for `Dnd`, `Td`, `Oh`, `I` and
`Ih`; that path is an extension, not a replacement for the Fortran-reference-compatible
label path. The vendored Fortran `symm.f` remains the reference source for
Fortran-reference operation builders and now includes `I/Ih` operation generation
alongside `Dnd`, `Td` and `Oh`.

Scalar primitives transform by atom permutation and, where appropriate, a sign:
stretches, bends and center distances are invariant scalars; torsions change
sign when the mapped torsion is reversed; out-of-plane coordinates use the
parity of the mapped substituent ordering. Fragment translations transform as
polar vector components under the operation matrix. Fragment orientations
transform as axial vector components using `det(R) R`. These vector transforms
still remain inside their own special coordinate families.

If a selected post-reduction block is not closed under the stored operations,
or if the operation character table is not available, GICForge falls back to
the imported Fortran-reference type-local SALC path and records
`LOCAL_BLOCK_SALC` in `[SYMMETRY_DIAGNOSTICS]`. This fallback is explicit: a
downstream optimizer that requires true point-group projectors can reject such
a definition by checking the stored method.

The local fallback groups one-term frozen GICs by:

- symmetry source block;
- primitive family;
- atom-type signature.

For each eligible local group, the first output coordinate is the normalized
sum of the source primitives. The remaining output coordinates are normalized
adjacent differences. Both projector and fallback transformations are written
directly in `[FROZEN_GICS]` as `COEFFS=primitive_id:coefficient`, and the B
matrix is built analytically as the same linear combination of primitive B
rows. The final GIC count therefore remains equal to the vibrational rank.

Pseudo-bond charts in `C1` require one additional, frozen rule. Artificial
cycle closure can generate more torsion candidates than the non-redundant
chart needs, and arbitrary adjacent sums and differences can then produce a
poorly conditioned torsional basis. SMITH first projects every torsion-candidate
Wilson row out of the selected non-torsional GIC span, diagonalizes the residual
Cartesian metric \(B B^\mathrm{T}\), and retains exactly the non-null torsional
complement required by the frozen vibrational rank. Eigenvectors are normalized
in primitive-coefficient space, sign-fixed deterministically and kept inside
the homogeneous `TORSION` family; no coordinate-specific scaling and no mixing
of stretches, bends or special fragment coordinates is allowed. Null residual
combinations are discarded, while any disagreement between the residual rank
and the required chart dimension is a hard error. The frozen diagnostic policy
is
`ORACLE_TYPE_BLOCK_PLUS_RESIDUAL_B_METRIC_TORSION_EIGENBASIS`.
Point groups with an available, closed operation representation continue to use
the point-group projector unchanged.

Symmetrized GIC names start with their assigned irreducible representation:
for example `A1StrS001`, `B2BendD001`, `AgFCDiS001` or `AStrS001` in `C1`.
The exact irrep label is stored separately in `IRREP=...`, while the coordinate
name uses a filesystem- and Gaussian-safe prefix.

For special coordinates, the intended symmetry source blocks are the protected
classes themselves:

- fragment-center distances;
- fragment-center to atom distances;
- fragment translations;
- fragment orientations;
- atom to virtual-center distances;
- hydrogen-bond distances.

The symmetrized block must preserve the family counts and the protected
semantic role. If symmetry projection would destroy these counts or produce
ambiguous labels, the correct behavior is a clean stop.

There is also a downstream physical invariant. After a Cartesian Hessian is
transformed to a symmetrized frozen GIC basis, the internal force-constant
matrix \(F\) and Wilson kinetic matrix \(G\) must be block diagonal in the
stored irreducible representations, up to numerical roundoff. GF/PED therefore
refuses a requested symmetry-block solve when off-block couplings are detected.
This is intentionally a hard error: cross-irrep couplings indicate a faulty
coordinate projector, wrong symmetry labels, inconsistent geometry/frame data
or an invalid Hessian/coordinate pairing, not a GF option to bypass.

The frozen `#GIC` section records `[SYMMETRY_DIAGNOSTICS]` with the method,
policy, status, transformed source groups and output labels. Human reports read
this stored diagnostic state; they do not recompute symmetry.

For optimization and least-squares refinement, the built `#GIC` header also
stores:

```text
SYMMETRY_GROUP ...
TOTAL_SYMMETRIC_IRREP ...
TOTAL_SYMMETRIC_GIC_COUNT ...
TOTAL_SYMMETRIC_GICS ...
```

Downstream modules must use this total-symmetric subset for
symmetry-preserving equilibrium refinement. In `C1`, all GICs transform as
`A`; in higher symmetry, only the GICs whose `IRREP` matches
`TOTAL_SYMMETRIC_IRREP` are active.

The helper `matrix_smith.symmetry.gic_symmetry_source_blocks` exposes these
homogeneous blocks to GICSYM implementations and reports. The grouping
contract, projector method and local fallback are explicit in the frozen
schema.

## Python And Fortran Backends

MATRIX keeps two Fortran layers:

- `engines/fortran/gicforge/frag_tric_bmat.f`, the MATRIX fragment/TRIC kernel
  that mirrors Python definitions for special coordinates and protected-first
  reduction;
- `engines/fortran/gicforge/reference_backend`, the strict
  Fortran77 GICForge source tree.

The reference tree is compiled with `engines/fortran/gicforge/compile_reference` and
is treated as a reference identity target. Python and Fortran paths are allowed
to coexist only when they share the frozen `#GIC` contract, family names,
protected-class policy, B-matrix definitions and regression fixtures.

The native Python API deliberately separates the stages that run at different
frequencies:

- `construct_gic_definition_from_xyzin`: topology-driven candidate generation,
  protected-first non-redundant reduction and frozen unsymmetrized GICs;
- `symmetrize_gic_definition`: post-reduction symmetry adaptation and active
  total-symmetric manifest;
- `build_gic_b_matrix`: analytic evaluation of the frozen definition for the
  current Cartesian geometry.

Optimizers and least-squares solvers call the first two stages once at setup
time, then call the B-matrix evaluator at every geometry iteration.

### Backend Parity Map

| Contract area | Python path | Fortran path | Regression gate |
| --- | --- | --- | --- |
| Primitive stretches and bond local classes | `matrix_smith.runtime.gicforge_python`, `matrix_smith.definition` | `MkBAL`, `MkGNCB`, `ORCLBND`, `ORCLLIG` | `matrix gicforge fortran-audit`, `test_matrix_fortran_smith.py` |
| Valence-angle local classes and high coordination | `matrix_smith.runtime.gicforge_python` local-equivalence, scored template selection and generic CN>=5 fallback | `MkGNCA`, `MkGNCALocSVD`, `ORCLLIG`, `ORCLTPL`, `ORCLACL`, `LocSVDJacobi` | ideal/distorted CN 5--9, generic CN 10/12, SF6 and square-antiprismatic ZrF8; Python/Fortran Cartesian-projector residual |
| Ring deformation and puckering source spaces | `RDef`, `RPck`, `QPck`, `PhiP` builders | `mkcyc.f` and `mksalc.f` ring blocks | pyrrole, azulene, pyrene, ribose, cyclottane |
| Butterfly and native OOP policy | protected special-coordinate classes; G16 improper translation is export-only | Fortran butterfly/OOP builders; legacy `ImpDih` retained only for audit | cubane, norbornanes, Gaussian ReadAllGIC examples |
| Symmetry projector and total-symmetric subset | `symmetrize_gic_definition` and point-group projector diagnostics | vendored `symm.f` plus Fortran audit B-row comparison | D6h, D5h, Oh, D2h, C2v corpus cases |

Exocyclic torsion orbit selection is also a B-row decision. A complete signed
local orbit is retained only if the analytic combined row passes nonzero-rank,
stability and local-continuity checks; otherwise the frozen contract records an
`ONEDIH` fallback. Threshold headroom is serialized for local ligand and
template decisions so a consumer can warn about a near-boundary assignment
without recomputing or changing it.
| B-matrix identity | `build_gic_b_matrix` analytic evaluator | `MkBNew`/`bmat.out` | Wilson-B row-space residual in the Fortran audit |

The metallocene gate includes both eclipsed ferrocene (`D5h`) and staggered
ferrocene (`D5d`).  The Fortran high-coordination angle generator uses the
same linear-angle threshold as Python, so linear Fe--ring-center directions are
not kept as ordinary bending rows and the Wilson-B row-space audit is a release
gate for both conformers.

## Gaussian ReadAllGIC And GF Cross-Checks

For Gaussian workflows generated from MATRIX symmetrized GICs, MATRIX keeps
three roles separate:

- the Gaussian input block is an external representation of frozen MATRIX GICs;
- the optimized Gaussian log supplies the final geometry, Cartesian Hessian and
  optional normal-mode table;
- SMITH rebuilds or reloads the frozen GIC schema from the final molecular state,
  not from the Gaussian input text.

The regression workflow therefore starts the post-run analysis from the
Gaussian log, not from the original `.gjf`, then promotes the log Hessian into
the same `xyzin` container. The checks are deliberately independent:

- the geometry read from the log archive/original frame must match the Hessian
  geometry;
- rebuilt SMITH GICs must keep the stored point group, irreps and protected ring
  coordinates;
- GF/PED with symmetry blocks must reproduce the Gaussian harmonic frequencies
  within printed-log precision;
- PED columns must be non-negative, normalized to 100%, and confined to the
  mode irrep;
- any non-negligible \(F\) or \(G\) coupling between different irreps is a
  regression in the coordinate/symmetry contract.

The Frisch cyclohexane puckering example is treated as a generation test, not
as a request to reproduce the hand-written Gaussian `Gcyc`, `Ccyc` and `Scn0`
input. Starting from the cyclohexane fixture with no `#GIC` and no
`#SMITH_SEMANTIC` section, SMITH constructs a D3d contract of rank 48/48 and
generates three ring-puckering GICs: `A1gRPck001`, `EuRPck001` and
`EuRPck002`. The exported Gaussian block is generated from the frozen contract.
The corresponding regression is
`test_frisch_si_cyclohexane_puckering_is_generated_without_hand_gic`.

## Reports

`matrix gicforge report molecule.xyzin [report.txt]` emits a readable report
from the frozen `#GIC` state. It includes backend, point group, rank, candidate
count, selected family counts, protected counts, reduction diagnostics, symmetry
source blocks and final frozen GIC labels. This report is intended for method
debugging and scientific review before GF, SEfit or anharmonic steps consume the
coordinates.

## Gaussian Export

Gaussian output is a representation of the frozen ORACLE GICs, not the owner of
the method. Native Gaussian primitives are emitted directly where possible.
Fragment and virtual-center coordinates are emitted through Gaussian ReadGIC
symbolic expressions using `Fragment(...)`, `XCntr/YCntr/ZCntr(...)`,
coordinate references and regularized exponential-map expressions.

When a frozen GIC is a linear combination, Gaussian export emits the same
linear combination of the primitive symbolic expressions. It does not silently
fall back to the first primitive in the combination.

The Gaussian block is therefore reproducible from the frozen `#GIC` section and
the saved geometry. It is not used as the internal source of truth for rank,
symmetry or B-matrix construction.

## Guarantees

For a successful build, GICForge guarantees:

- the final GIC count equals the vibrational rank;
- all selected rows have finite analytic B rows;
- special protected coordinates are selected before ordinary coordinates;
- the frozen primitive list, Gaussian export and B-matrix rows refer to the same
  coordinate labels;
- downstream modules can restart from `xyzin` without rerunning topology,
  fragmentation or coordinate selection.

Any violation of these guarantees is a contract failure and should stop the
pipeline before GF, SEfit, thermochemistry or anharmonic analysis starts.
