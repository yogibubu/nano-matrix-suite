# MATRIX Internal Coordinate Framework

This document is the MATRIX adaptation of the internal-coordinate architecture
notes from the `newcoord` repository.  It is a refactoring contract, not a
request to redesign the mathematics.  GICForge numerical behaviour is
preserved unless a change is explicitly justified, tested, and documented.

## Guiding Rules

- Topology is built before geometry-dependent analysis.
- Geometry is evaluated before coordinate values and B rows.
- Chemically meaningful coordinate definitions are generated before numerical
  reduction.
- Numerical linear algebra is confined to reduction, symmetrization and GF-like
  stages.
- Every stage appends information to the shared molecular/xyzin model and must
  not silently invalidate earlier stages.
- Deterministic output is mandatory whenever chemically possible.
- New coordinate types are integrated by adding a generator, registering it and
  adding regression tests.

## Pipeline

The canonical coordinate workflow is:

```text
Input
  -> topology perception
  -> topology analysis and validation
  -> geometry evaluation
  -> redundant primitive generation and B evaluation (ORACLE)
  -> SONIC coordinate construction (SMITH)
  -> semantic request resolution
  -> coordinate classification
  -> redundancy elimination
  -> symmetrization
  -> validation and serialization
```

In MATRIX this maps to:

| Stage | MATRIX owner | Notes |
| --- | --- | --- |
| Input/import | ORACLE import and QM adapters | Reads XYZ, QM output or SMILES; writes shared xyzin sections. |
| Topology | ORACLE perception / matrix-chem | Owns bonds, rings, fragments, synthons and validation. |
| Geometry | ORACLE import + ORACLE perception | Owns coordinates, inertia, symmetry thresholds and auxiliary-node positions. |
| Redundant primitive generation | ORACLE perception / matrix-chem | Freezes ordinary local primitives, reference values and the Wilson B contract. |
| SONIC construction | SMITH/SONIC | Consumes ORACLE primitives; adds special/composite rows, classification, reduction and symmetry adaptation. |
| Semantic request resolution | SMITH semantic layer | Substitutes/retains user-protected coordinates and attaches observable definitions before rank selection. |
| Classification | SMITH policy layer | Assigns coordinate family, reduction class and symmetry block. |
| Redundancy elimination | SMITH reducer | Uses analytic B rows and type-local rank logic. |
| Symmetrization | SMITH symmetrizer | Projects only after a globally non-redundant basis exists. |
| Downstream use | TRINITY, LINK, MORPHEUS, DVR, VPT2/VCI | Consume frozen GIC/SYCART definitions; they do not rebuild coordinates. |

## Data Ownership

Topology contains graph-only data:

- atoms and atom properties;
- bonds and bond orders;
- rings, fused rings, spiro and bridged systems;
- fragments and pseudo-bonds;
- auxiliary-node definitions;
- synthon/equivalence classes.

The topology contract is serialized in `#TOPOLOGY` with schema
`matrix.xyz.topology.v3`. SMITH consumes `[BONDS]`, `[BOND_ORDERS]`,
`[BOND_ORDER_COMPONENTS]` and `[RINGS]` from this section; it may report how
the data were used, but it must not rediscover a second graph. Complete QM
observations use Mayer orders; otherwise the whole structure uses the shared
Pauling estimate. Ring-puckering flexibility is therefore a
relative intra-ring policy applied to normalized bond orders and their
ORACLE-owned pi/pi-pi indices, not a private
simple/double/aromatic classifier inside the coordinate generator.

Pseudo-bonds are topology policy, not a hidden GIC patch.  In
`SPECIAL_COORDINATES` mode fragments remain separate and SMITH adds protected
inter-fragment coordinates.  In `PSEUDO_BONDS` mode selected weak contacts are
inserted into the graph before primitive generation; they can generate ordinary
stretches, bends and torsions, but they must not create artificial ring
coordinates.

Geometry contains coordinate-dependent data:

- Cartesian coordinates;
- centers of mass and geometric centers;
- inertia tensor and principal axes;
- fragment orientations;
- instantiated auxiliary-node positions.

The ORACLE `#PRIMITIVES` source contract contains:

- redundant ordinary primitive definitions;
- their reference values;
- reference-geometry and Wilson-B fingerprints;
- B-matrix dimensions and rank.

The SMITH coordinate definition contains:

- coordinate type and family;
- participating atoms or auxiliary nodes;
- parent primitives for composite coordinates;
- generating algorithm;
- semantic id, request type and provenance when a `#SONIC_SEMANTIC` request was
  resolved into the row;
- reduction class;
- symmetry block;
- provenance.

The frozen `#GIC` and `#SYCART` xyzin sections are the contract consumed by
later tools.  TRINITY, MORPHEUS and anharmonic modules must not reparse Gaussian
ReadAllGIC blocks or regenerate topology to reinterpret those coordinates.

Semantic coordinate requests are an upstream intent layer, not a second
Gaussian-style GIC language.  `PROTECT` requests become rank candidates with
stable provenance and `OBSERVABLE` requests become functions evaluated from the
frozen coordinate values and B rows by the chain rule.

## Coordinate Generator Boundary

Each coordinate type has one logical generator.  The current production path is
still the Fortran-reference-compatible SMITH/GICForge implementation; the generator registry
is a migration boundary for gradual refactoring.

A generator may:

- read topology and geometry;
- create coordinate definitions;
- attach metadata and provenance.

A generator must not:

- mutate topology;
- perform redundancy elimination;
- perform symmetrization;
- diagonalize matrices or solve eigenproblems;
- manipulate Hessians.

Generation and evaluation are separate module boundaries.  Coordinate
construction, semantic substitution, rank reduction and symmetry assignment run
once when a frozen contract is built.  Value and B-matrix evaluation runs from
that frozen contract at every optimizer or refinement iteration.

## Accuracy-ladder geometry refinements

The shared correction contract lives in `matrix_chem.accuracy_ladder` and uses
the ORACLE primitive/B layer. Core--valence is transversal to the L0--L3
valence ladder. BL1 conjugation and PL1 selected-pair terms are empirical L1
refinements. This terminology follows the JCP_IS1 accuracy-ladder reference;
the historical BDPCS labels are not names of this service.

The correction is applied to primitive bond-length targets with a Gaussian
weight centered at the sum of covalent radii.  The operational a posteriori
model is the CV_radial Gaussian transformer: the locality weight multiplies
radius-aware period-line atomic amplitudes. This calibration is unique and no
consumer can select an alternative. The explicit CV_radial bond-class displacement
table is retained as calibration and diagnostic data only, because those
class shifts represent a local-response limit that depends on MP2-FC
information and are not valid standalone a posteriori geometry amplitudes.
If a tool needs class labels for validation or reporting, ORACLE topology,
bond orders, synthons and effective atomic numbers provide that context; the
geometry correction itself remains the Gaussian posterior model.  The
corrected primitive vector can be back-transformed directly by ORACLE for a
primitive-space structural refinement, or projected through a frozen SONIC
coefficient matrix for a SONIC-constrained task. This coefficient projection is required because
symmetry-adapted coordinates may combine bond lengths with coefficients
different from one; common examples include equivalent bonds in rings and local
`XY3` stretch SALCs.

The L1 application has two successive local refinements. BL1 applies the
JCP_IS1 Gaussian conjugation residual to C=C and C=S primitives. PL1 adds the
calibrated O--H···O(H) Gaussian/angle term to hydrogen-bond pseudo-bonds while
holding the corrected covalent primitives fixed. Pseudo-bonds are generated
for both intra- and interfragment hydrogen bonds; a nearest-pair minimum
spanning tree completes the coordinate source for otherwise disconnected
fragments. Perception may be broader than calibration, and an uncalibrated
contact must never silently inherit O--H···O(H) parameters.

LINK owns the optimization form of CV: a sum of atomic-factorized exponential
pair potentials with analytic energy, gradient and Hessian. Its parameters are
not interchangeable with the ORACLE posterior displacement model.

If `#CARTESIAN_HESSIAN` is present, ORACLE can project it into PIC, preserve the
full minimum-norm primitive Hessian and serialize a synthon/Hessian-typed sparse
MM model in `#PIC_FORCE_FIELD`. The usable model retains only significant
chemically local cross terms and reports all other significant couplings;
torsion--torsion terms are explicit two-dimensional-Fourier warnings. Typed
equilibrium parameters are refitted against the analytic non-bonded gradient,
so the total field has zero force at the QM equilibrium geometry. Dihedral
diagonal terms are stored as periodic cosine/sine series. All typing,
sparsification and spectral thresholds are explicit contract data.

Consumers must keep Hessian and metric geometry roles explicit.  A Cartesian
Hessian supplied by an external program belongs to its source geometry and must
be transformed with the Wilson B matrix evaluated at that source geometry.  If a
CV-corrected structure is requested for the kinetic metric, only the metric
Wilson matrix and \(G = B M^{-1} B^T\) are rebuilt at the corrected geometry.
With no geometry correction both B matrices are identical.

Current extraction status:

| Generator | Status | Behavioural contract |
| --- | --- | --- |
| `StretchGenerator` | Extracted in `matrix_smith.generators.generate_stretch_coordinates` | Must remain identical to the stretch part of `definition._primitive_candidates`. |
| `LocalXHStretchGenerator` | Extracted in `matrix_smith.generators.generate_stretch_coordinates` | Uses the same opt-in X-H policy as SMITH; TRINITY treats only these rows as local X-H. |
| `LocalSymmetryAngleSALCGenerator` | Implemented in the Python and Fortran SMITH paths (`--local-salc` / `LOCSALC`) | Frozen ORACLE ligand classes define center domains; ring edges define independent color-preserving dihedral domains. Equivalent primitive blocks use A1-first canonical Helmert SALCs, ring bends/torsions use closure-compatible Fourier rows, and every row reports domain, pseudogroup, confidence and pruning status. `LOCSVD` remains diagnostic only. |
| Other generators | Still embedded in the Fortran-reference-compatible SMITH path | Must be extracted one family at a time with golden tests before behaviour changes. |

## GIC Construction Closure Criteria

The GIC construction is considered complete only when these conditions hold for
both Python and Fortran paths where both exist:

- the same normalized topology inputs produce the same primitive families,
  protected coordinate groups, rank and active non-redundant coordinate count;
- ring coordinates are never eliminated by unrelated coordinate families;
- cyclic bends, RPck components, butterfly coordinates, native out-of-plane
  coordinates, linear bends, fragment-center coordinates and local X--H
  stretches have explicit reduction classes;
- symmetrization builds SALCs without mixing coordinate families and preserves
  protected special-coordinate classes;
- non-total-symmetric coordinates are frozen in Gaussian optimization inputs,
  while total-symmetric coordinates remain active;
- Gaussian improper dihedrals and expanded torsional components are created
  only by the G16 `.gjf` writer and never replace native primitive or SONIC rows;
- diagnostics list protected coordinates, eliminated coordinates, rank
  decisions, symmetry blocks, local pseudogroups, local A1/pruned status and
  ring bond-order flexibility factors;
- the golden corpus compares MATRIX Python, MATRIX Fortran and original
  validated behaviour for labels/families, symmetry blocks and selected B rows.

## Reduction and Symmetry Boundary

Reduction receives generated coordinates and analytic B rows.  It may use
modified Gram-Schmidt, rank-revealing logic, BBt diagnostics or transformed
Hessian information when available.  Tie-breaking must prefer chemically
meaningful coordinates when numerically stable.

Symmetrization receives the already non-redundant coordinate set.  It must
preserve coordinate families and avoid mixing unrelated physical motions.  A
symmetry-adapted coordinate basis that cannot reproduce the expected
vibrational representation is a contract failure, not a downstream GF problem.

## Regression Corpus

Changes to coordinate construction, reduction, symmetry labels, B rows or
downstream GF use require tests on representative systems:

- acyclic molecules;
- isolated rings;
- fused and polycyclic rings;
- spiro and bridged systems;
- linear molecules;
- weak complexes and pseudo-bonds;
- metal/auxiliary-center cases when relevant;
- Python/Fortran comparison where the Fortran path exists.

The Frisch cyclohexane puckering probe is part of this corpus.  It starts from
an input with no `#GIC` and no `#SONIC_SEMANTIC` section, builds the \(D_{3d}\)
contract, and verifies that the generated Gaussian export contains the
`A1gRPck001`, `EuRPck001` and `EuRPck002` ring-puckering rows rather than
hand-written `Gcyc`, `Ccyc` or `Scn0` variables.

Golden tests should compare at least coordinate counts, labels/families,
selected primitive/GIC rows, symmetry diagnostics and B-row numerical values
where available.
