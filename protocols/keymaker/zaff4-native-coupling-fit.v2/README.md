# Joint local and nonlocal native ZAFF4 fitting

Installed owner: `matrix_architect.native_nonlocal_fit.run_native_nonlocal_protocol`.
The preceding local-only protocol v1 remains available separately.

```sh
architect zaff4-nonlocal request.json
keymaker --zaff4-nonlocal-fit request.json
```

Requests use `matrix.architect.zaff4_nonlocal_request.v1`, with
`required_host`, `memory_gib: 128`, `workers`, `parent_field`, `observations`,
`nonlocal_observations` and a fresh `output_directory`. Both commands call the
same registered owner. Numerical execution belongs on the declared remote host.

The native parent must contain the complete APOC CM5 baseline. KEYMAKER's
ARCHITECT hierarchy prescribes PBE0/def2-SVP on the declared reference geometry
and complete CM5/Mayer observables. Estimated charges are rejected. Fitting a
bonded residual with one population baseline and changing charges afterwards
would invalidate the residual decomposition.

Local observations are non-pickled NPZ arrays with `reference_angstrom`,
`displacements_angstrom`, `indices_3`, `values_3_cm`, `indices_4`, `values_4_cm`
and JSON `metadata_json` under
`matrix.architect.sparse_modal_derivative_observations.v1`, including source
hashes and `unprinted_as_zero: false`.

Nonlocal observations provide `reference_angstrom`, `coordinates_angstrom`,
`energies_hartree`, `gradients_bohr`, `hessians_bohr` and JSON `metadata_json`.
Gradients/Hessians are flattened Cartesian derivatives in Eh/bohr and
Eh/bohr². Metadata uses `matrix.architect.nonlocal_egh_observations.v1`,
`role: calibration`, source hashes and an explicit `target_definition`.
All points use the same frozen atom order and Cartesian frame.

The joint fit uses actual local measurements and nonlocal E/G/H. The native
runtime retains radial/angular/Fourier functions, their defining-bond switches,
and the complete frozen nonbonded field. Redundant quadratic mixed terms are
removed under reference-gradient/Hessian controls; anharmonic native support
is selected by rank, whole-term significance and refitting over the full
calibration set. A passing result remains a candidate until separate independent
QM points and the hierarchy's domain/asymptotic gates pass. Previously held-out
points explicitly moved into calibration cannot certify that fit.
