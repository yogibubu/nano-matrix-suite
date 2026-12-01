# Qualified single-hole electronic references

Protocol: `zaff-single-hole-reference.v1` (KEYMAKER library v28).

Run on the explicitly declared and verified compute host:

```sh
KEYMAKER --zaff-single-hole-reference request.json
```

The request schema is `matrix.architect.single_hole_reference_request.v1`.
It supplies `compute_host`, a positive integer `processors`, `output_directory`
and a `job`. The job is the existing `matrix_pyscf.reference_replay` input:
fixed configuration ID and retained/validation role; immutable source JSON and
checkpoint paths and SHA-256 digests; the isolated degenerate-fragment
reference; and `single_hole_multistart` with the finite orbital angles
`[pi/4, pi/2, 3*pi/4]` and `maximum_cycles: 80`.

These angles rotate electronic orbitals, not nuclei. The original determinant
supplies the fourth polarization. Symmetry-incompatible mixed polarizations
are recorded explicitly. Geometry, atom ordering, electronic Hamiltonian,
spin, nuclear symmetry and observation role are preserved. Checkpoints resume
unfinished searches; completed searches and unchanged force-qualified
endpoints are reused.

For an independently approved acquisition at a new nuclear geometry,
`matrix_pyscf.mcpdft_points.prepare_mcpdft_reference` prepares the native
reference without evaluating nuclear forces. Transfer a geometry-changing
checkpoint guess through the native SCF checkpoint projection; the separate
common-state checkpoint option requires identical nuclear geometries and
must not be used for this purpose. Save the initial energy/checkpoint packet
at the new geometry, then invoke this fixed-geometry protocol. Root selection
therefore precedes the endpoint-force evaluations. The acquisition's finite
geometry list and global force-evaluation budget remain binding, including
failed evaluations and restarts.

A declared degenerate-fragment replay without the finite search is rejected,
including cached packets. A simple source-copy option cannot bypass this gate.
The native variational energies select the reference; fit errors and rate
constants never select an electronic solution. The exact two-orbital,
three-electron representation adds no multideterminant correlation. Analytic
forces use its energy-preserving single-orbital representation.

If the occupied/active gauge stalls the two-orbital CASSCF optimizer, the
same single-hole determinant can be optimized with native ROHF Newton and
mapped back through the shared single-hole construction. Both endpoint
energies must be preserved within 1e-8 hartree. The original stationarity
and force-precision thresholds still apply; convergence flags alone do not
authorize export. This route is restricted to the exact single-hole space
with unfrozen orbitals.

Before export, check the declared comparison, retained lower-reference energy,
CI-root and pair evidence, and two stationary endpoint stages agreeing within
1e-8 hartree and 1e-6 hartree/bohr. Source fingerprints and the protocol request
remain fixed. Protocol output binds both the electronic-result JSON and final
checkpoint; changing either invalidates reuse.

The result has `qualified: true` only for the electronic reference and always
has `zaff_field_qualified: false`. Field fitting uses retained E/G blocks only;
all controls and their complete derivative blocks remain excluded from
coefficient estimation and parameter selection. The complete retained and
validation sets must pass both 1e-4 hartree and 1e-4 hartree/bohr gates before
ZAFF can generate further sampling or enter capture. A field or a passing
regional subset cannot certify its own electronic data or replace this full
validation gate.

The executable owners are `matrix_architect.reference_gate` and
`matrix_pyscf.reference_replay`; the existing complete-field and BANE gates
remain in `matrix_architect.capture_generation` and
`matrix_kinetics.qualified_capture`.
