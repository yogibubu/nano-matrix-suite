# LINK–SENTINEL 1.1: Cartesian local-minimum evaluations

This optional minor extension preserves the frozen 1.0 envelope, point forms,
units and evaluation semantics. Existing strategies continue to emit 1.0.
LINK advertises `capabilities.cartesian_local_minimization: true`; a client
must see this capability before requesting the new action. The 1.1 response
schema is `schemas/extensions/link_sentinel_response_v1_1.schema.json`. The message
`schema` remains `matrix.link.sentinel.response.v1`; `protocol_version` is
`1.1` for the new action. The original 1.0 JSON schema remains unchanged.

## Explicit local minimization

A new point supplies `cartesian_coordinates_angstrom` as an ordered `natoms × 3`
array, `local_optimization` as an object, `evaluation_owner: "link"` and
`requested_properties: ["energy"]`. It supplies no variable or SONIC vector.
The Cartesian array is the proposal to minimize, not a displacement in the
frozen SONIC chart. Existing variable/SONIC points remain single evaluations.

LINK delegates the new action to `matrix_link.optimize_geometry` through
`matrix_link.local_minimum.minimize_cartesian_candidate`. The minimizer,
step construction and convergence rules are the existing LINK implementation.
All Cartesian degrees of freedom are active; proposals are independent C1
candidates. The calculator profile still selects the energy/gradient backend.
No alternate optimizer or automatic electronic acquisition is introduced.

`local_optimization` may set `max_steps`, `gradient_tolerance`, `step_tolerance`
and `energy_tolerance`. Omitted values retain `OptimizerSettings` defaults.
Integer budgets and positive finite tolerances are validated before execution.
The local seed, optimizer cache, trajectory and convergence report are retained
per point. An unconverged local optimization fails the exchange and is never
accepted as a basin minimum.

The next request contains the converged Cartesian geometry and its energy.
Its `execution.local_optimization` records convergence, step count and the LINK
summary path; evaluation counts include the gradients used for minimization.
Projected SONIC values remain diagnostics in the outer frozen coordinate
contract. The basin-hopping strategy consumes the returned Cartesian geometry.

## Basin-hopping configuration and restart

Use `strategy: "basin-hopping"` (alias `"bh"`) with a homogeneous atomic cluster.
The optional `local_optimizer` object supplies the four controls above.
SENTINEL keeps Metropolis decisions, random state and structural reduction;
LINK owns each requested local minimization. Energies that have not yet been
evaluated are checkpointed as JSON `null` and restored internally as infinity.
The initial Cartesian reference and in-flight proposals survive a restart.
LINK's pending-point checkpoint also preserves the explicit minimization action.
No local relaxation is requested for existing scan, GA or Monte Carlo clients.

The unrelaxed bootstrap reference is excluded from the basin-minimum archive.
Only returned points carrying a successful local-convergence record are consumed.
CYPHER infers identical-atom permutations for homogeneous clusters, including
tetrahedral Ag20. Its existing near-degenerate-frame resolution is applied at
every cluster size, so small differences from the local convergence tolerance
do not turn equivalent symmetric poses into separate families. Structural RMSD
cutoffs and the existing 0.05 near-degeneracy criterion remain unchanged.
