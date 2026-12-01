# Conserved topology and internal force-field construction

## Ownership and standard routes

ORACLE perceives the molecular environment and freezes its synthons, atomic
charges, effective atomic numbers and continuous bond orders in
`OracleForceFieldTopology`. `freeze_force_field_topology` consumes an existing
perception; it does not repeat charge, bond-order or topology calculations.
The JSON snapshot carries provenance, reliability, reactive atom indices,
an epoch and a content fingerprint. It retains fractional orders unchanged.

SMITH selects the local SONIC pool and combinations appropriate to the case,
including reactive coordinates and combinations of different families.
`bind_force_field_chart` binds the selected definition and atom ordering to
the ORACLE snapshot. It does not invent reactive coordinates or re-perceive
the chemistry. The inverse geometry runtime checks geometric independence.

ARCHITECT is the construction boundary for both force fields:

- Reliable topology, GFN-FF: ORACLE -> ARCHITECT/GFN-FF -> LINK/SYCART.
- Reliable topology, ZAFF: ORACLE -> SMITH -> ARCHITECT/ZAFF -> LINK/SONIC.
- Uncertain topology: TBLite/SYCART before topology-dependent construction.

OpenMM is not part of this standard and is not required. Its historical
calculator remains available for compatibility; no interface or regression
was deleted. The explicit `gfnff_reference` backend remains a reference,
not the production implementation.

## Executable construction boundaries

`prepare_gfnff_model` verifies complete ARCHITECT term coverage, atom order,
connectivity and total charge against the ORACLE evidence, then attaches the
snapshot to a copied model. The existing GFN-FF compiler also accepts
`oracle_topology=` to do this at compilation. `build_gfnff_runtime` constructs
the existing resident native runtime from that model. Its original energy,
gradient, coordination response and EEQ solution are unchanged: ORACLE
population evidence is not substituted for the variational EEQ charges.
Existing previously compiled artifacts remain readable for compatibility.

`build_zaff_sonic_objective` consumes the bound SMITH chart and an incremental
`SonicFamilyRegistry`. Each factory receives the original ORACLE snapshot,
the selected local primitives and explicit family parameters. A term can
span several local coordinates (ring switches/couplings, special torsions,
mixed families) without being reduced to a scalar harmonic SH potential.
Factories return the existing analytic local kernel contract. Unknown
families, absent provenance, mismatched epochs, and incomplete coordinate
coverage are rejected. Coordinates controlled exclusively by nonbonded
interactions must be declared explicitly with `nonbonded_only_labels`.
The nonbonded factory receives the same ORACLE snapshot.

The resulting LINK objective evaluates in active natural SONIC; Cartesian
geometry is reconstructed only as required by compatibility and nonbonded
evaluation. The exact inverse-map adjoint and curvature are used. A compact
construction identity is attached to each evaluation; the full topology
and family provenance are retained once on the objective, not duplicated
into every per-step record.

Construction imports runtime modules, never the reverse: LINK and the
resident ZAFF/GFN-FF evaluator do not import ARCHITECT. This preserves the
existing package architecture and avoids construction overhead in the loop.

## Adaptation boundaries

Adaptation currently means explicit construction for a conserved topology
epoch. A new ORACLE snapshot requires a newly bound SMITH chart and a new
objective. Old chart identities are rejected. Topology reliability and
reactive regions are explicit inputs, not inferred from a high gradient.

Automatic reaction detection, family parameter training, model interpolation
and production optimizer dispatch are not silently enabled by this API.
The registry supplies the extension mechanism, not parameters for unknown
chemistry. A coordinate-only change must preserve the physical potential;
a physical model update needs controlled energy/gradient continuity and an
explicit Hessian/history transfer or reset. Such transitions require their
own molecular tests. In particular, ZAFF never requires an obligatory
GFN-FF/SYCART preoptimization.

The force-field and inverse-map code has no new global dense Hessian or
pseudoinverse. Uniform conditioning, bounded neighbor growth, charge-solver
cost and total optimization scaling still require measured validation.
Molecular optimization tests are intentionally deferred until after the
requested commit and synchronization.

## Pre-commit verification

The selected local unit/derivative/architecture suite passed 103 tests with
one thread. It includes the new construction contracts and the earlier
SONIC, nonbonded, native GFN-FF parity and EEQ regressions. No molecular
optimization campaign was launched in this step.
