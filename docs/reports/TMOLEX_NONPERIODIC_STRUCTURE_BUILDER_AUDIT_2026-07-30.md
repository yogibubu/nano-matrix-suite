# TmoleX nonperiodic structure-builder audit

Date: 2026-07-30

## Scope

This audit compares the nonperiodic TmoleX structure builder with existing
MATRIX ownership boundaries. Periodic `riper` functionality is excluded.
Primary references are the official
[TURBOMOLE 8.0 manual](https://manual.turbomole.org/v8.0/) and the official
[TmoleX 4.4 tutorial](https://www.turbomole.org/wp-content/uploads/2019/10/Tutorial-tmolex-4-4.pdf),
especially sections 3.2-3.10.

## Feature mapping

| TmoleX builder feature | Existing MATRIX owner | Decision |
|---|---|---|
| Import XYZ, SDF and related molecular formats | ORACLE input and `matrix-chem` | Already covered |
| SMILES-to-3D construction | SWITCH, with internal graph provenance | Already covered |
| Stored building blocks | `matrix-fragments` library contract | Partly covered |
| Fragment merging by atoms, bonds, or overlap | `matrix-fragments.overlap_assembly` | Already covered and automated |
| Explicit translation and rotation of disconnected fragments | LINK rigid-pose coordinates | Already covered |
| Bond, angle and torsion editing | SMITH/SONIC and LINK | Already covered |
| Frozen coordinates and scans | SMITH, LINK scans, SENTINEL sequential/torsion-grid strategies | Already covered |
| UFF/MOPAC preoptimization | External low-level optimizers through LINK | Available, but rejected as a mandatory SERAPH filter |
| Local/remote job throttling | Keymaker job routing | Already covered |

## Implemented features

### 1. Explicit reusable attachment sites

TmoleX stores connection-atom metadata and a substitutive name next to each
building block. MATRIX fragment records currently preserve atom membership,
frame, charge and multiplicity, but not a versioned list of attachment sites.

Optional attachment-site records are now stored in the topology-backed
`#FRAGMENTS` contract and exposed by `matrix-fragments`. Each site contains:

- a stable site identifier;
- the connecting atom;
- the atom or leaving group to replace, when present;
- a local outward direction or frame;
- allowed bond-order/element classes;
- a human-readable substitutive label.

This belongs to `matrix-fragments`, not SERAPH. SENTINEL may consume realized
poses later, but does not infer covalent attachment chemistry.

### 2. Geometry-only overlap repair

TmoleX offers a cheap rearrangement that reduces van-der-Waals overlap without
performing a force-field optimization. `matrix-fragments` now provides a
deterministic rigid-fragment repair that reduces rejected initial docking poses
while preserving every internal fragment geometry. It:

- translate/rotate only declared rigid fragments;
- use the existing ZAFF radii and clash diagnostics;
- stop once the hard-overlap deficit is removed;
- record the displacement and failure reason;
- never contribute an energy or replace the subsequent L0 single point.

This is compatible with the new SERAPH handoff because it is a feasibility
repair, not GFN-FF, UFF, or semiempirical geometry optimization.

### 3. Docking as an initialization alternative

SENTINEL now accepts `initialization: docking` explicitly, while the old
`site-guided` spelling remains a compatibility alias. LINK owns rigid
single- and multi-contact fitting; SENTINEL only selects the initial population
from the resulting scored candidates. A multi-contact pose uses the weakest
acid/base complementarity-accessibility score, so one strong contact cannot
hide a poor second contact.

The uracil-water integration test confirms that this distinction matters:
single-contact seeds populated the wrong N1/O2 cyclic family, whereas
simultaneous two-contact docking also generates the experimental N3/O2 `uw1`
family. Experimental rotational constants are used only to validate that test,
never to generate or rank the GA population.

The categorical motif signature uses a soft 0.35 occupancy threshold. This
retains the experimental bent N3-H...Ow contact (about 146 degrees); the
underlying continuous H-bond score remains the Pareto descriptor.

## Features deliberately not imported

SERAPH must not reproduce the TmoleX UFF/MOPAC preoptimization as a mandatory
selection stage. In the uracil and 2-thiouracil hydrate workflows, a low-level
geometry relaxation can remove a spectroscopically valid basin. The production
sequence therefore remains:

1. chosen SENTINEL initializer (random, hypercube, docking, hybrid, or scan);
2. GFN-FF exploration and Pareto/CYPHER reduction;
3. L0 single points on untouched candidate geometries;
4. L0 and then L1 geometry optimization of the L0-selected structures.

No periodic builder functionality is in scope.
