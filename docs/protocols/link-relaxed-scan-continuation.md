# General LINK / KeyMaker relaxed-scan continuation

`link-relaxed-scan-hessian-continuation.v1` is owned by
`matrix_link.scan_restart`, independently of the molecule, electronic state
or subsequent nuclear-motion model. Its preparation stage performs no QM.

Every new constrained amplitude receives the preceding accepted geometry,
electronic checkpoint and accumulated BFGS matrix. A partially calculated point
keeps its own more recent accepted matrix and native gradient. Source files are
preserved. The first point alone may use the explicitly configured initial
Hessian. Never silently replace a transferred BFGS matrix by a model Hessian.

BFGS entries are derivatives with respect to the same frozen scalar GICs.
A rigid input reorientation rotates the Cartesian covectors, while leaving
these entries unchanged. LINK checks the active labels, primitive definitions,
GIC combinations, scalar values and Wilson-row covariance. Incompatible
coordinates stop the transfer. Reusing an approximate seed does not assert
that the physical Hessian is unchanged between different geometries.

Use either command interface:

```sh
matrix link scan-continuation request.json --output prepared.json
KEYMAKER --relaxed-scan-continuation request.json --scan-continuation-output prepared.json
```

The request schema is `matrix.link.relaxed_scan_continuation_request.v1`.
Provide `target_xyzin`, `source_pose`, `target_pose`, and either `current` or
`previous`. A record contains `LINK_directory` and `source_xyzin`. Set
`same_point: true` for a current-point restart. Each pose has a 3×3 `rotation`
and a three-component `translation_angstrom`, using row-vector coordinates.

`prepare_relaxed_scan_continuation` returns the qualified matrix, the native
electronic checkpoint, the saved state-fingerprint source and, for same-point
recovery, the rotated native gradient at the new coordinate origin.
`scan_continuation_evaluations` binds the latter to the standard LINK cache and
APOC interfaces. The optimizer receives `initial_hessian`; no electronic job
is needed merely to transfer or re-read the Hessian.

The finite ESALC-I path owner uses this LINK stage when the request sets
`reuse_bfgs_hessian: true`. It records the LINK protocol fingerprint alongside
its existing path protocol. Electronic model, convergence criteria, amplitude
plan and per-point/total budgets remain explicit and unchanged by the transfer.

For an explicitly requested repair of a legacy scan that used a model seed,
`repair_legacy_seed` can supply that initial matrix and the accepted secants,
plus the preceding point's pose and restart record. LINK first replays its
existing BFGS update routine and requires reproduction of the archived matrix
to 1e-8. It then applies exactly the same accepted secants to the inherited
previous-point matrix. This repairs the seed while retaining completed work;
a missing or inconsistent history blocks the repair.

## Curvilinear input generation (v2)

`link-relaxed-scan-hessian-continuation.v2` adds the general LINK
`curvilinear_scan_seed` operation. The existing nonlinear internal-coordinate
inverse changes the requested coordinate while retaining the other internal
values in the **initial guess**. Subsequent relaxation still optimizes the
same active directions. This avoids artificial bond stretching caused by a
straight Cartesian normal-mode shift before chemical perception.

The imported seed is checked again for its complete internal values and then
passes the unchanged ORACLE validation. No bond, valence, distance-perception
or electronic convergence threshold is relaxed. New and reused files are
validated on every preparation; mere file existence cannot bypass a prior
failure. Corrected seeds use content-identified directories so original failed
inputs and all electronic checkpoints remain available. V1 remains accessible
for reproducing the earlier explicit seed policy.
