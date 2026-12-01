# SMITH architecture

SMITH owns coordinate construction, symmetry reduction, GIC/SYCart/SONIC
definitions and derivative diagnostics. ORACLE owns perception and frozen
geometry state; KEYMAKER owns orchestration. The facade is compatibility-only.

Use `matrix_smith.smith_capabilities()` for host diagnostics and
`matrix_smith.write_smith_checkpoint()` for resumable diagnostic workflows.

KEYMAKER may consume `matrix_smith.smith_workflow_plan()`; it remains the sole
workflow owner. The Python coordinate kernel is accessed through `matrix_smith.coordinate_kernel`.

## Ring-coordinate roles

Ring puckering models are selected by scientific role, not by an implicit
consumer-specific default. `OPERATIVE` uses the local `triangular_flap` chart,
`GLOBAL` uses CHARM for global sampling and force-field surfaces,
`DESCRIPTOR` uses Cremer--Pople components for reporting and clustering, and
`LEGACY` is read-only compatibility. The role-to-model table is defined in
`matrix_smith.policy`; a new workflow must record its role in provenance.
