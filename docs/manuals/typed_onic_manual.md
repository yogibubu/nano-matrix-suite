# TONIC, CONIC, SONIC and typed-ONIC

## Purpose and taxonomy

ONIC is the common typed, non-redundant coordinate algebra. The task fixes
the orientation of the chart without changing that algebra:

- **TONIC** — Task-Oriented Non-redundant Internal Coordinates, the general
  framework;
- **CONIC** — Continuity-Oriented Non-redundant Internal Coordinates for
  exploration and continuous PES representations;
- **SONIC** — Symmetry-Oriented Non-redundant Internal Coordinates for
  exploitation, optimization and local analysis.

SMITH owns coordinate construction, symmetry adaptation, block typing and
derivatives. LINK consumes the frozen chart for realization and optimization.
Keymaker selects the task route and transports the artifact without
interpreting or rebuilding its coordinates.

## Self-contained artifact

A launchable typed-ONIC enriched XYZ contains both sections below:

- `#ONIC_BLOCKS`: the audited direct-sum contract, block order and global
  rank/null-space evidence;
- `#TYPED_ONIC`: canonical JSON containing that contract and every delegated
  frozen `GICDefinition` payload.

The schema is `matrix.smith.typed_onic_artifact.v1`. The section and the
embedded composite have independent SHA-256 identities. LINK verifies both,
then verifies every delegated payload schema, checksum, atom frame, reference
geometry and row order. A mismatch fails closed.

Python construction uses the one canonical writer:

```python
from matrix_smith import write_typed_onic_artifact

write_typed_onic_artifact(
    "complex.xyzin",
    composite_definition,
    payloads={"SUB1": substrate_gics, "MOL1": molecule_gics, "POSE1": pose_gics},
)
```

Payloads are required only for delegated representations. They are serialized
inside the artifact; callers do not inject them into LINK at launch time.

## Typed blocks

The current public representations are:

| Kind | Representation | Role |
| --- | --- | --- |
| substrate | `SYMMETRY_ADAPTED_CARTESIAN` | Exact site-symmetry Cartesian subspace |
| substrate | `INVERSE_DISTANCE_PROJECTOR` | Nonlinear substrate chart from frozen `1/r` sources |
| substrate or molecule | `NATURAL_INTERNAL` | Existing domain-first frozen SMITH chart |
| relative pose | `EXPONENTIAL_MAP` | Continuous collective translation/rotation sextet |
| relative pose | `PSEUDO_BOND_CONTACT` | Local six-dimensional frozen contact chart |

The direct sum is accepted only if its ordered Wilson rows have the exact
whole-system internal rank, annihilate rigid motion, span the complete
derigidified Cartesian space and are covariant under the retained symmetry.
Blocks retain their native units and are not globally redelocalized.

For hydrogen-bonded complexes, pseudobonds are normally the efficient local
choice when they do not create a problematic pseudo-cycle. Exponential
mapping is the continuous and more general choice for exploration and is
preferred when contact closure makes a local pseudobond chart ill-conditioned.
This is a representation choice, not a molecule-specific rule.

## LINK command line

The direct command is:

```bash
matrix link typed-onic complex.xyzin \
  --run-dir run \
  --optimized-xyzin optimized.xyzin \
  --backend xtb
```

It is the compatibility surface for:

```bash
matrix link optimize complex.xyzin \
  --coordinate-kind typed_onic \
  --run-dir run \
  --optimized-xyzin optimized.xyzin \
  --backend xtb
```

The complete frozen coordinate order is mandatory. `--coordinate` and active
subsets cannot override a typed artifact. Keymaker exploitation detects a
self-contained typed handoff and selects `typed_onic` automatically. A legacy
`#ONIC_BLOCKS` record without `#TYPED_ONIC` remains inspectable but is not
directly launchable.

As for every MATRIX calculation, launch authorization and the displayed
process/thread/memory plan remain mandatory. The coordinate artifact does not
bypass resource or backend policy.

## B-prime

All current typed blocks declare `GENERAL_SPARSE_B_PRIME`. LINK exposes the
complete ordered derivative through `TypedOnicRuntime.b_prime()`. It reuses
the representation-independent ARCHITECT/ZAFF sparse Wilson-matrix derivative
kernel and its parallel five-point, fourth-order centered stencil. The
evaluator checks that block order, labels and Cartesian dimension remain
frozen at every displaced geometry.

B-prime is not evaluated during ordinary geometry optimization. It is an
explicit path for complete curvilinear Hessian transformations and frequency
calculations. This keeps routine optimization independent of its cost while
providing the full chain rule when requested.

## Integration fixtures

The public integration gate includes:

- NH3 on a finite water/ice network with both pseudobond and exponential-map
  adsorption charts;
- NH3 on a finite pristine pyrene model of graphene, using domain-first SONIC
  substrate coordinates;
- NH3-C60 with the exact direct-sum rank `174 + 6 + 6 = 186`;
- the existing C3v M13-NH3 fixture with Cartesian and inverse-distance
  substrate alternatives.

These are general contract tests: they contain no molecule- or point-group-
specific branches in production code.

## Capability inspection

```bash
python - <<'PY'
from pprint import pprint
from matrix_smith import smith_capabilities
pprint(smith_capabilities()["onic"])
PY

matrix-keymaker --package-registry-json
```

The package registry reports SMITH artifact construction and B-prime, LINK
runtime/optimization, the direct CLI and Keymaker routing as distinct
capabilities. The same source contract is portable across macOS arm64 and
Linux x86_64; only external QM providers and native acceleration remain
host-specific.
