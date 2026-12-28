# Spatial SERS from a retained quantum response

`matrix_trinity.quantum_field_response` uses converged real restricted orbitals;
it never starts an SCF. The metal can be represented by retained MOUSE data or
by explicitly supplied complete Cartesian DFT response matrices. Physical
singlet dipole vertices include the electronic sign and the square root of two.
The ordinary MOUSE optical-response API supplies TDA or coupled full response.

The `matrix.trinity.quantum_field_response.v1` request selects the backend,
response approximation, retained state or matrix archive, damping, probe
coordinates in bohr and an explicit list of laser and Stokes wavelengths.
MOUSE requests contain `orbital_state` and `parameters`; a `saved_quantum`
request contains `response_archive` and can reuse a content-bound response
checkpoint. Relative filenames are resolved against the request directory.

The returned fields include the incident unit field. They are resolved into
three incident and three output Cartesian components at every frequency and
probe. Available representations are the total cluster dipole, atomic charges
and dipoles, and atomic charges, dipoles and quadrupoles. Exact AO electric-field
operators additionally provide the field of the complete induced density.
Charge neutrality, reconstruction of the complete AO dipole from atomic
moments, and consistency with the full optical-tensor column are separate
acceptance conditions. A partial Cartesian symmetry sector requires its
own qualified symmetry expansion and is rejected as a complete tensor.

`matrix.trinity.quantum_spatial_sers.v1` combines a field request with standard
complex Raman tensors in angstrom^2/sqrt(amu), incident and reciprocal complex
polarizations, and temperature. Each mode must have its own Stokes field. A
multi-probe request requires distributed molecular Raman contributions; a total
molecular tensor is never copied to every site. Excitation and reciprocal fields
are contracted bilinearly before taking the squared modulus. Enhancements use
the identical isolated molecular tensor and polarization convention.

Both request schemas are dispatched by the existing
`matrix_trinity.sers.run_sers_protocol` owner, used by KeyMaker's `--sers` route.
A direct Python call is:

```python
from matrix_trinity.sers import run_sers_protocol
result = run_sers_protocol("request.json")
```

The focused remote tests cover both response approximations, charge/dipole
closure, exact-operator contraction, partial-sector rejection, the versioned
request dispatcher and the individual Stokes-frequency guard. Fixed-parameter
Ag20 and Au20 controls additionally qualify the retained-state route without
new SCFs. The publication data retain each request, response, parameter set and
orbital-state archive.


## Induced-density and orbital-reference checks

`induced_density_diagnostics` compares the atomic reconstruction with the actual
AO dipole vector, including transverse components. It separately checks the
charge operator and, when supplied, the complete optical-tensor column. Small
transverse components are not replaced by assumed symmetry zeros. Complete
Cartesian requests still reject a genuinely inconsistent optical tensor.

`matrix_pyscf.reference_state.retain_response_orbitals` saves the exact MO
coefficients, energies, occupations and symmetry labels used by response
amplitudes. The archive is bound to the electronic-source content and its
orbital-frame signature. Restoring coefficients avoids arbitrary sign changes
or rotations of degenerate orbitals when the numerical thread count changes.
Altered sources or mutated arrays are rejected. Legacy archives require an
explicit qualification flag and an independent response-residual check by the
caller; they are not silently treated as qualified checkpoints.

Nine focused tests cover the field protocols, nonzero off-diagonal dipoles,
incorrect optical tensors, retained degenerate orbital frames, source/array
mutations and legacy qualification. The Ag20 and Au20 fixed-orbital full-response
checks on Oracle also recovered their saved laser solutions, with moment
closure below 2e-11 atomic units and electronic residuals below 1e-10. A replay
with a different thread count verifies restoration of the saved orbital frame.
Numerical records are in
`docs/development/response_moment_closure_20261227/`. The remaining Stokes and
basis/ECP enhancement comparison is a separate calculation still in progress.
