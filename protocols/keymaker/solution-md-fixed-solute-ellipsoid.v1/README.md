# Fixed-solute solution MD: qualified compiled and Metal execution

The existing immutable protocol remains
`solution-md-fixed-solute-ellipsoid.v1`. KEYMAKER calls
`matrix_gui.owner_engines.simulation_boundary.resolve_boundary_contract` for
the boundary and `matrix_gui.owner_engines.owner_bridge.run_mifune_bridge` for
rigid propagation. No alternative integrator or solvent potential is defined
by this execution note.

For the indole application, the explicitly selected two-shell boundary uses
the existing default shell count, one-angstrom end clearance and fixed
principal-axis solute pose. ARCHITECT constructs the spherical parent,
whole-molecule solute cavity, affine center deformation and clipping. The
parent is built at its assigned density with the existing
`_build_tip3p_fb_ice_at_parent_density` owner; density compensation is applied
to the final ellipsoid only. The density criterion retains the native integer
molecule-count tolerance. Completed preparations are reused by their hashes;
changing bath size creates a separate system and preserves the earlier bath.

Execution uses the existing MIFUNE rigid BAOAB Langevin map and the same
implicit-midpoint quaternion drift (tolerance 1e-13, at most 20 iterations).
Independent orientations execute in the portable C++/OpenMP extension.
Collision-free bodies are batched; near-wall bodies retain the existing
60-iteration event location and elastic impulse. This applies to every rigid
solvent species, including asymmetric tops; it is not an approximation for
water alone. Projectors, OU updates and kinetic reductions use compiled NumPy
operations with the original interleaved Gaussian stream.

The optional `matrix_mifune.gpu.TorchPointChargeElectrostaticOperator` reuses
the existing Torch Coulomb definition. On Apple Metal, its compiled FP32
kernel sums all other charge sites for every target, with no cutoff or force
clock. One SIMD group handles each target; charge, coordinate and output
buffers remain resident and are reused. The final scalar energy reduction,
rigid state, wall/reflection operations and remaining analytic potentials
retain FP64. Existing C++ Lennard-Jones kernels retain their physical switch.
The full-system continuum field is evaluated once; algebraically cancelling
water-only evaluations are omitted.

Before selecting this execution mode, compare with the preserved FP64 field
and scalar integrator on the actual prepared systems. The indole
`qualify_acceleration.py` checks the native propagation map, both NVE fields,
forces at three points of each trajectory, fixed solute pose, wall clearance
and bitwise stochastic restart. Its recorded, prespecified gates include the
existing 0.010 kcal/mol/water NVE range over 200 steps at 0.5 fs. GPU force
error must be below 1e-5 hartree/bohr and energy error below
0.001 kcal/mol/water. These are execution qualification gates, not a claim
about the accuracy of the atomistic model.

`examples/indole_explicit_solvent/launch_keymaker.py` supplies the actual dense
packing, signed native boundary acknowledgement and complete prepared state
to the existing KEYMAKER bridge. The field factory rejects changed field
sources, compiled extension, input parameters, prepared states or missing
qualification. Each replica owns its buffers. A canonical serialized
quaternion is restored without another round of normalization; fixed pair
ordering makes forces independent of neighbor-list cache history.

The physical protocol manifest and catalog are unchanged: the physical model,
scientific gates and construction ownership are retained. User-approved
settings, implementation identities, precision and test results accompany
each run. Production still requires completed equilibration and ensemble
analysis. [Indole execution evidence](../../../docs/research/mr_pbe/indole_explicit_solvent/acceleration_20261224/README.md).

## Production continuation

The indole `start_production.py` adapter consumes the completed equilibration
v2 checkpoint and actual trajectory. It calls the existing MIFUNE monitoring
and CYPHER solvent-observable owners and records their results alongside the
restart/trajectory hashes. A fresh Hamiltonian check precedes a byte-identical
checkpoint copy into a separate production directory. The global clock and
both stochastic streams continue; the production trajectory starts empty.
The request explicitly records the production start step, requested segment
length and equilibration evidence hash. The existing KEYMAKER bridge remains
the propagator. No field, time-step, thermostat or boundary change is made by
this handoff. [Production evidence](../../../docs/research/mr_pbe/indole_explicit_solvent/production_20261224/README.md).
