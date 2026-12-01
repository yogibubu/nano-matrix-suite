# RINGS, ORACLE, and ARCHITECT publication boundaries

This record freezes the cross-manuscript ownership and numerical provenance
used by the July 2026 publication builds.

## ORACLE

ORACLE owns molecular perception and its versioned topology contract:

- weighted connectivity and the deterministic Horton minimum cycle basis;
- canonical cycle order, completeness, atom--ring and bond--ring incidence;
- label-preserving automorphism orbits for elementary rings and connected ring
  systems, admitted only when they extend to the complete labelled graph;
- region-local construction of ordinary primitive internal coordinates and
  their compact analytic Wilson rows.

ORACLE does not define ring-puckering coordinates, fit force-field parameters
or claim force-field transferability. Large-ring validation establishes
topological and primitive-rank scaling only.

## RINGS

RINGS consumes the frozen ORACLE cycle and automorphism record. It owns:

- balanced-flap, CHARM, local-U and comparison Cremer--Pople charts;
- curvilinear puckering-coordinate construction and canonical phase choice;
- analytic sparse Wilson \(B\) and \(B'\) objects;
- selected-row back-transformation and complete-molecule reconstruction.

RINGS does not repeat cycle perception and does not promote its xTB Hessians to
evidence of transferable force-field parameters.

## ARCHITECT

ARCHITECT consumes both provider records. It owns:

- topology-independent collective electrostatics and switched Exp-PE terms;
- topology-dependent local stretch, bend, torsion and puckering corrections;
- nonbonded subtraction, stationarity refits and sparse Hessian selection;
- ZAFF serialization, zoom levels and common Cartesian/GF validation.

The current four-case fields use APOC populations recomputed directly from
Gaussian FCHK wavefunctions. Their compiled Z0--Z3 parameter counts are:

| Molecule | Z0 | Z1 | Z2 | Z3 |
|---|---:|---:|---:|---:|
| Glycine | 139 | 174 | 174 | 300 |
| Phenol | 95 | 127 | 156 | 331 |
| Uracil | 93 | 116 | 138 | 276 |
| Cyclohexanol | 1326 | 1326 | 1326 | 1326 |

Cyclohexanol is an explicit negative result: no sparse candidate passes the
joint Hessian, regional-curvature and mode-shape gate. The former
376-parameter value must not be quoted as a compiled ZAFF level.

## Shared invariants

- One topology authority: downstream modules never perceive a private graph.
- Molecular point-group symmetry may accelerate one QM calculation but never
  defines transferable force-field coordinates.
- Every benchmark freezes source hashes and the exact ring-coordinate
  definition hash.
- Transferability claims distinguish global collective-field screening from
  type-resolved local-parameter validation.
