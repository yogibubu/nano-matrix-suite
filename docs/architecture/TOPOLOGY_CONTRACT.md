# MATRIX Topology Contract

ORACLE perception owns topology perception. Downstream tools must consume the
frozen `xyzin` sections and must not rebuild a private graph unless an explicit
restart asks ORACLE perception to regenerate topology from a new geometry.

## Sections

- `#TOPOLOGY` uses `SCHEMA matrix.xyz.topology.v3`.
- `#AROMATICITY` uses `SCHEMA matrix.xyz.aromaticity.v1` and stores the
  geometry-conditioned aromatic decision and local-plane projection policy
  without changing the frozen graph contract.
- `#SYNTHONS` uses `SCHEMA matrix.xyz.synthons.v3`.
- `#FRAGMENTS` uses `SCHEMA matrix.xyz.fragments.v1` when present.
- `matrix.xyz.*.v1` and `oracle.xyz.*.v1` schemas remain accepted for imported
  first-release files.

`#QM_POPULATION` (`matrix.qm.population.v1`) is the sole electronic population
contract and is owned by APOC. It contains complete CM5 and Mayer data plus
provenance; ORACLE never reparses a backend-specific density.

`#TOPOLOGY` stores one-based atom indexes, the frozen bond graph, one and only
one bond order for every stored bond, canonical elementary ring records and
aromaticity annotations.  Its `[AUTOMORPHISMS]` subsection exposes the
label-preserving automorphisms of every elementary ring and connected ring
system under the nested schema `matrix.xyz.topology_automorphisms.v1`. If APOC provides a complete Mayer set,
that set is used; otherwise ORACLE uses its geometric Pauling estimate.  The
smooth quantity used internally to perceive connectivity is explicitly a graph
weight, not a second bond order, and is not serialized as one.  MOL/SDF/MOL2
bond types remain import metadata and never become an alternative ORACLE model.
Charges analogously use CM5 at the QM level and the unique electronegativity
estimate at the geometric level. The QM level is selected only when both the
CM5 and Mayer vectors are complete; otherwise the entire state uses the
electronegativity/Pauling level and never mixes the two. ARCHITECT/ZAFF is
stricter: it requires the APOC CM5/Mayer level by default.

### Perception execution model

The geometry-first implementation uses a conservative two-stage execution
model without changing this scientific contract:

1. a vectorized distance preperception applies the necessary discrete
   distance bound and supplies a sparse candidate graph;
2. ORACLE evaluates its coordination-dependent continuous connectivity only
   on those graph candidates before accepting the discrete graph;
3. the complete local-pair distances and coordination numbers remain in the
   `ContinuousGraph`;
4. dense `CONNECTIVITY`, `BO`, `BO_SIGMA`, `BO_PI`, and `BO_PI_PI` matrices
   are materialized together on first access.

The preliminary graph is never serialized or treated as an independent
chemical model. It cannot add an edge, and it removes only pairs that fail a
necessary distance condition already present in the discrete ORACLE
definition. Lazy matrices are reconstructed from the retained full local-pair
state with the same continuous formulas. Ring perception therefore consumes
the same final ORACLE graph, while graph/ring-only consumers avoid allocating
and filling five dense matrices they do not inspect.

Version 3 resolves the single bond order into canonical sigma, first-pi and
second-pi (pi-pi) indices in `[BOND_ORDER_COMPONENTS]`:

```text
COLUMNS ATOM_I ATOM_J BO BO_SIGMA BO_PI BO_PI_PI
```

The decomposition is owned by ORACLE and satisfies
`BO = BO_SIGMA + BO_PI + BO_PI_PI`. Without an external Mayer
order, BO is the ORACLE Pauling expression
`exp[(Rcov_i + Rcov_j - R_ij)/0.30 Angstrom]` with fixed Mantina--Truhlar
radii. Coordination-dependent Pyykko radii are used for effective atomic
descriptors, not to define an alternative bond order. A short
one-sided C2 ramp activates
the first pi index above order 1 and the pi-pi index above order 2. The
`#SYNTHONS` section also stores the incident `SIGMA_INDEX`, `PI_INDEX` and
`PI_PI_INDEX` for each atom. Downstream tools must consume these indices;
they must not reconstruct `max(BO-1,0)` or introduce private integer bond
classes. Legacy v1 files remain readable and their components can be derived
from the saved total order by the same centralized ORACLE function.

Ring perception is deliberately not "all simple cycles". ORACLE perception first enumerates
chordless cycles in the non-metal covalent graph, then selects a deterministic
minimum cycle basis over GF(2). This removes perimeter cycles in fused PAHs,
diagonal cycles in cages and metal-containing artificial cycles in metallocenes.
Metal-ring interactions are represented later by interaction centers and
special coordinates, not by adding metal atoms to `#TOPOLOGY [RINGS]`.

The ring-basis policy is written into every generated topology section:

```text
RING_BASIS_POLICY CHORDLESS_NONMETAL_MINIMUM_CYCLE_BASIS
RING_CANDIDATE_COUNT ...
RING_BASIS_RANK ...
RING_BASIS_COUNT ...
RING_BASIS_ALLOWED_ATOMS ...
RING_BASIS_ALLOWED_EDGES ...
RING_BASIS_EXCLUDED_ATOMS ...
```

These diagnostics are part of the topology golden hash, so a change in ring
candidate enumeration, rank, selected basis size or metal exclusion is visible
before SMITH/GICForge sees the graph.

### Labelled ring automorphisms

ORACLE, not SMITH, enumerates the chemically admissible permutations.  Vertex
labels preserve element, discrete synthon signature, external attachments and
ring incidence; edge labels preserve the ORACLE bond class and ring incidence.
Every candidate ring map must additionally extend to an automorphism of the
complete labelled molecular graph.  Thus substituents with an identical first
atom but different downstream constitution cannot be exchanged.
Consequently an unlabelled simple N-cycle has its full dihedral group, whereas
heteroatoms, substitution, fused edges and spiro/bridged incidence reduce that
group automatically.  Both elementary-ring and complete ring-system maps are
stored so consumers can select the appropriate scope without reconstructing a
graph.

```text
[AUTOMORPHISMS]
SCHEMA matrix.xyz.topology_automorphisms.v1
LABEL_POLICY ELEMENT+SYNTHON_SIGNATURE+EXTERNAL_ATTACHMENTS+RING_INCIDENCE/BOND_CLASS+RING_INCIDENCE+FULL_GRAPH_EXTENSION
ORBIT_COUNT 2
ORBIT 1 KIND=RING_SYSTEM INDEX=1 ATOMS=1,2,3,4,5 COUNT=2
MAP 1 PERMUTATION=1,2,3,4,5
MAP 2 PERMUTATION=2,1,5,4,3
```

`ATOMS` defines the local ordering.  Each one-based `PERMUTATION` is a
source-to-image map in that local ordering.  `COUNT=1` is retained explicitly
for an asymmetric orbit; `ORBIT_COUNT 0` plus `NONE` is written for acyclic
systems.  The nested schema makes this addition backward compatible with
readers of `matrix.xyz.topology.v3` that ignore unknown subsections.

## Geometry Inputs

ORACLE import can currently create the initial geometry from:

- plain XYZ;
- Gaussian input/log-style geometries;
- Gaussian formatted checkpoints (`.fchk`, `.fch`);
- MOL and SDF V2000 records;
- Tripos MOL2 files;
- SMILES through the internal SWITCH graph and Cartesian-seed contract.

SDF/MOL/MOL2 are structure-file adapters, not independent topology engines.
They provide atoms, Cartesian coordinates and optional explicit bond orders;
ORACLE perception still owns the normalized topology, synthons, fragments and
validation sections written to `xyzin`.

## Validation

`matrix validate` now checks topology content, not only section presence:

- bond and bond-order indexes must be valid;
- every frozen bond must have a bond order;
- every v3 bond must have non-negative sigma/pi/pi-pi components whose sum
  matches the unique value in `[BOND_ORDERS]`;
- nontrivial molecules must not contain isolated topology atoms;
- ring edges must be present in the frozen bond graph;
- declared fragments must use valid atom indexes and cover the molecule.

Weak-complex policy remains explicit. Pseudo-bonds may connect fragments for
internal-coordinate construction, but they must not silently create artificial
ring topology. Fragment special coordinates and pseudo-bonds are therefore
separate policy choices above the frozen graph.

## Golden Snapshots

Topology has its own golden corpus:

```text
tests/fixtures/golden_corpus/matrix_topology_snapshots.json
```

The snapshot hash covers bonds, bond orders, elementary rings, ring relations,
aromaticity and connected fragments. A small readable subset of ring relations
is kept in the file for diagnosis; the full relation set is still protected by
the hash.

Create a snapshot or report with:

```bash
matrix topology snapshot molecule.xyzin topology_snapshot.json
matrix topology report molecule.xyzin topology_report.txt
```

SMITH/GICForge, GF, MORPHEUS and future fragment/nano-LEGO tools should all use
this same topology contract rather than duplicating graph perception.
