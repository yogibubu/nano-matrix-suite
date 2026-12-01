# SWITCH

SWITCH (SMILES Writing and Interpretation of Topology, Chirality and
Hydrogens) is the internal MATRIX boundary from names and SMILES to a stable
molecular graph and a reproducible Cartesian seed.

## Contracts

- `parse_smiles` handles branches, disconnected components, aromatic atoms,
  isotopes, formal charges, explicit hydrogens, atom classes, ring closures,
  directional bonds and tetrahedral/square-planar/trigonal-bipyramidal/
  octahedral stereochemical declarations.
- `resolve_name` checks the resident bilingual catalog, then an explicit local
  cache, and contacts PubChem PUG REST only when remote resolution is enabled.
  Every result carries its source and identifier.
- `build_cartesian_seed` uses compiled shortest paths and the shared
  CPU/GPU-aware MATRIX diagonalizer through 256 graph atoms. Larger components
  use deterministic linear graph growth to avoid dense cubic storage and work.
- Valence completion uses angular O/S, pyramidal N/P, trigonal and tetrahedral
  templates. Declared tetrahedral, coordination and alkene stereochemistry is
  transferred to the initial Cartesian geometry.
- `render_molecule_svg` and `render_molecule_png` provide deterministic,
  explicit-H two-dimensional depictions, including charges, isotopes,
  multiple/aromatic bonds and stereochemical wedges.
- `parse_smarts` implements a documented fail-closed SMARTS subset;
  `find_substructure_matches` performs chirality-aware matching and
  `maximum_common_connected_subgraphs` provides deterministic connected MCS.
- `canonical_atom_ranks` and `canonical_smiles` give a versioned,
  permutation-invariant identity while preserving tetrahedral and E/Z
  stereochemistry.
- `enumerate_stereoisomers` expands unspecified tetrahedral and alkene centers
  with an explicit upper bound and symmetry-based deduplication.
- `perceive_aromaticity` normalizes conservative five- and six-membered Kekulé
  systems. Geometry-aware final aromaticity remains an ORACLE responsibility.
- ORACLE's `build_synthon_fingerprint` produces continuous, soft-binned atom
  and bond features with generalized Tanimoto or cosine comparison.

## Ownership

SWITCH depends on `matrix-chem` and `matrix-numerics`. LINK may relax a SWITCH
seed with GFN-FF. ORACLE consumes the resulting geometry and perceives its
continuous chemical state. SWITCH never imports LINK or ORACLE, so this path
does not create a dependency cycle.

KEYMAKER calls SWITCH directly for name resolution, SMILES validation,
two-dimensional depiction and Cartesian construction. Fragment overlap,
substructure and common-subgraph assembly also use SWITCH. RDKit is not a
runtime dependency of these paths; it remains only an optional legacy
MMFF/UFF compatibility mode and an independent conformance reference.

## Command-line surface

`matrix switch` exposes `parse`, `name`, `seed`, `depict`, `canonical`,
`match`, `mcs` and `stereoisomers`. Outputs are deterministic; JSON-producing
commands use zero-based graph indices, while XYZ follows its ordinary atom
order.

## Reproducible benchmark

Run:

```bash
python tools/benchmarks/benchmark_switch.py
```

On the 2026 Apple development host, the deterministic seed (including
hydrogens) required approximately 0.013, 0.053, 0.099 and 0.195 seconds for
linear alkane graphs with 64, 256, 512 and 1000 carbon atoms, respectively.
The benchmark records the selected dense or linear layout in JSON.
