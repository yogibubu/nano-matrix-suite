# SMITH representation contract

The canonical design policy is maintained in the separate design repository:
`software/MATRIX-ToDo/docs/SONIC_REPRESENTATION_POLICY.md`.

The implementation is intentionally layered:

- scalar SONIC charts remain the compatibility path for local optimisation and
  existing GIC/Gaussian workflows;
- periodic sine/cosine embeddings are requested explicitly for continuous
  global PES exploration, EVB and DeltaML;
- quaternion/exponential-map requests are used for rigid-pose exploration;
- Cartesian realisation remains the only interface to QM and external tools.

The public implementation lives in `matrix_smith.representation_contract` and
`matrix_smith.representation_request`. LINK, TRINITY, ZAFF, ARCHITECT and
MIFUNE use adapters and must not implement private coordinate transformations.

Compatibility rules:

1. Existing scalar SONIC/GIC consumers remain valid.
2. A global PES request must declare `PERIODIC_EMBEDDING`.
3. A rigid exploration request must declare `QUATERNION_POSE`.
4. Every embedding must validate its unit-circle constraint and every
   quaternion its unit-norm constraint and gauge.
5. Existing SMITH realisation, ring-path, rotation-atlas, LINK and MIFUNE
   algorithms are reused; this contract does not create parallel algorithms.

## Typed ONIC blocks

ONIC is the shared non-redundant algebra beneath TONIC, CONIC and SONIC.  A
typed composite is a direct sum of separately owned substrate, molecular and
relative-pose blocks; it is not an HDLC pool obtained by appending atomic
Cartesians to ordinary internal-coordinate primitives.

`SYMMETRY_ADAPTED_CARTESIAN` substrate blocks are built by the single public
SMITH Cartesian kernel.  The declared atom subset must be closed under every
operation of the exact retained site group.  SMITH removes its external
motions once (three for a monatomic subset, five for a linear subset and six
for a nonlinear subset), then selects complete isotypic subspaces.  An E, T,
G or H subspace is therefore never truncated one component at a time.

Every newly built substrate block stores an explicit right-handed structural
site frame, its ordered site anchors, the frozen reference, coefficient rows,
irreps, full representation matrices, ranks, tolerances and covariance
diagnostics.  The site frame, rather than an inertia eigenframe, fixes the
component gauge.  The exact retained molecular/site group is authoritative
for the serialized irreps; local substrate symmetry is retained separately as
provenance.  Cartesian values are frozen linear displacement combinations and
their Wilson rows are constant. Their contribution to general B-prime is
therefore exactly zero and is handled by the shared sparse direct-sum
derivative path.

The legacy `#SYCART` writer and MORPHEUS Cartesian model call this same kernel;
they do not maintain private projector implementations.  Existing frozen
records remain readable because their explicit coefficient matrices already
fix the old gauge, while every new typed Cartesian request must declare at
least three site anchors.

`INVERSE_DISTANCE_PROJECTOR` is the nonlinear alternative for the same owned
substrate block.  Its frozen source order contains every declared pair
`1/r_ij` (or an explicit fixed pair list), and each analytic source Wilson row
has support only on its two atoms.  Production rank reduction diagonalizes the
smaller Cartesian Gram matrix `B.T @ B`; it never allocates the dense
source-space projector `B @ pinv(B)`.  That projector is available only through
an explicitly size-bounded audit helper.

The retained source space is frozen at the reference and expressed in the
same deterministic, site-framed Cartesian-dual gauge as the Cartesian
alternative.  Consequently its reference Wilson rows span—and in this gauge
equal—the derigidified Cartesian rows, while subsequent values and first
derivatives are evaluated from the same frozen inverse-distance combinations.
The contract records pair order, rank and nullity, nonzero Gram spectrum,
conditioning, singular-distance threshold, validity radius, orientation
stratum and provenance. No silent rediagonalization is permitted. Complete
B-prime is available through the explicit shared sparse derivative path. New
inverse-distance requests require the same three ordered site
anchors used to fix the Cartesian gauge.

`NATURAL_INTERNAL` molecular blocks do not introduce another coordinate
generator.  They select an atom-owned subchart from an existing frozen,
domain-first `GICDefinition`, require its sparse analytic Wilson matrix to have
exact molecular rank (`3N-6`, `3N-5`, or zero for an atom), and reject any
Cartesian support outside the owned atoms.  The typed block stores the frozen
GIC order, families, irreps, isotypic grouping, native mixed-unit policy and
payload checksum.  Runtime values and Wilson rows are always delegated to the
existing frozen-GIC evaluators; coordinates are never regenerated or globally
redelocalized.  A block-local GIC payload can be mapped onto arbitrary global
atom indices, while a full-system payload is filtered by exact ownership.

`EXPONENTIAL_MAP` relative-pose blocks likewise adapt, rather than replace,
the existing frozen fragment-coordinate implementation.  A block selects one
complete homogeneous `FTRANS/FROT` sextet connecting two disjoint owned atom
blocks.  Translation remains a polar, reference-body-fixed three-vector;
orientation remains the axial quaternion/exponential-map three-vector used by
the SMITH evaluator, LINK rigid-pose realization and fragment rotation atlas.
The adapter requires one shared reference frame, one moving frame, modes
0--2 in each family, exact rank three per family and rank six jointly.  It
records the frame anchors, chart/rebase policy, native angstrom/radian units,
payload checksum, conditioning and rigid-motion audit.  Runtime values and
analytic sparse Wilson rows are delegated to the frozen GIC payload, and the
polar and axial source families are never mixed during symmetry adaptation.

The direct sum is accepted only after a whole-system Jacobian audit.  SMITH
concatenates the frozen block rows in contract order, normalizes rows only for
the scale-independent numerical audit, and checks the attained rank, the six
dimensional rigid null space, equality with the complete derigidified
Cartesian row space, and covariance under every retained operation.  This
does not assert Euclidean orthogonality between blocks and does not alter their
units or definitions.  A passing audit is serialized by
`build_audited_composite_onic_definition`; a deficient or non-covariant direct
sum cannot be frozen as a passing contract.

`PSEUDO_BOND_CONTACT` is the local relative-pose alternative to
`EXPONENTIAL_MAP`. It wraps exactly six independent frozen interfragment GIC
rows, audits their support and rank on the union of two disjoint owned blocks,
and delegates values and Wilson rows to the existing natural-coordinate
evaluator. The contact topology remains owned by ORACLE/SMITH; the typed
adapter performs no molecule-specific contact inference.

`write_typed_onic_artifact` serializes the passing composite and every
delegated frozen GIC payload into the checksummed `#TYPED_ONIC` section while
retaining `#ONIC_BLOCKS` for standalone contract inspection. This makes the
artifact sufficient for LINK, CLI and Keymaker launch without process-local
payload injection.

The deterministic C3v M13--NH3 integration fixture exercises the complete
construction with both substrate choices.  In both cases the ordered ranks
are 33 (substrate), 6 (natural NH3 internals), and 6 (relative pose), giving
the exact whole-system rank 45 and nullity 6.  Its component counts are
`10 A1 + 5 A2 + 30 E-components`, i.e. `10 A1 + 5 A2 + 15 E`; the
inverse-distance branch additionally verifies 78 pair sources, rank 33,
nullity 45, and the same substrate Cartesian row space.  Both contracts must
round-trip byte stably through the canonical enriched-XYZ section.

Additional integration fixtures cover NH3 on a finite water network with both
contact representations, NH3 on a pristine finite pyrene graphene model, and
NH3--C60. The last case verifies the exact direct-sum rank
`174 + 6 + 6 = 186`.

## Native LINK consumption

LINK compiles a passing serialized composite through `TypedOnicRuntime`; it
never infers block ownership, ordering, payload identity, or coordinate
families.  Delegated natural and relative-pose payloads are resolved by block
identifier and revalidated against the schema, checksum, atom frame and
reference geometry recorded by SMITH.  Runtime evaluation concatenates block
values and sparse Wilson rows in frozen contract order and reports rank and
conditioning separately for every block.

Cartesian substrate targets first use their exact constant linear predictor.
Complete unit `FTRANS/FROT` sextets use LINK's existing finite rigid-fragment
predictor and rotation atlas.  The established row-equilibrated nonlinear
corrector then enforces the simultaneous direct-sum target, so substrate,
molecular and pose coordinates are checked together instead of allowing a
later block to overwrite an earlier one.  Inverse-distance blocks use bounded
continuation before the same corrector.  Fixed atoms and caller-supplied
Cartesian projections are passed to the canonical LINK solver.  The result
records global iterations plus residual, maximum residual, rank, condition and
status for each block. No second coordinate engine is introduced. Ordinary
optimization does not evaluate B-prime; an explicit
`TypedOnicRuntime.b_prime()` call reuses the general parallel sparse
ARCHITECT/ZAFF five-point derivative kernel for complete Hessian
transformations and frequencies.

The canonical LINK optimizer accepts that compiled runtime as the
`typed_onic` coordinate model.  At every accepted geometry it obtains the
ordered analytic Wilson operator from the same runtime, constructs LINK's
existing physical metric and Cartesian projector, and delegates finite target
realization back to the compiled mixed-block solver.  Trust-region control,
gradient projection, Hessian updates and GDIIS therefore remain the ordinary
multi-backend LINK algorithms.  An end-to-end M13--NH3 harmonic-backend
gate exercises substrate, molecular-internal and relative-pose coordinates in
one optimization without launching an external calculation.
