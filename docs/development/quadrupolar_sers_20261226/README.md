# Complex atomic quadrupoles in SERS

## Existing numerical components and extension

The implementation reuses `omega_fqfmu` for the published charge/dipole
material response, `omega_matrixfree.AtomisticInteraction` for its interaction
operator, `multipolar_field.atomic_multipole_field` for induced electrostatic
fields, and `sers.sers_stokes_lines` for complex Raman amplitudes. The native
`matrix_gfn2.multipole` cumulative moments and their existing C++ adjoint provide
the XTB atomic moments and AO field operators. Repository tools for the previous
metal-response fit are unrelated to this extension; no fit was performed here.

The missing functions were the reciprocal charge–quadrupole, dipole–quadrupole
and quadrupole–quadrupole couplings in the classical atomistic response and
their inclusion in the ordinary SERS and optical-scan requests.
`omega_quadrupoles` adds these couplings using analytic Gaussian Coulomb
derivatives and the existing direct/iterative solvers. Large particles use
bounded row blocks; small particles can cache their matrices.

## Physical convention

The atomic tensor is Theta_ij = integral rho(3 r_i r_j-r^2 delta_ij)/2.
Five orthonormal symmetric-traceless components describe it. Its susceptibility
beta is defined by Theta = beta ST(grad E), with beta in bohr^5. The supplied
static susceptibility fixes the Gaussian quadrupole radius through its
Coulomb self energy. There is no fitted quadrupole-strength multiplier.
The current self-consistent classical extension accepts homogeneous explicit
particles; unsupported dielectric-core, alloy and molecular-feedback combinations
are explicitly rejected. Those existing charge/dipole paths are unchanged.

For XTB-GFN2+, atomic quadrupoles are extracted from the same induced electronic
density as its charges and dipoles. They refine the spatial representation;
the electronic poles and calibrated strengths are unchanged.

## Input and output

The ordinary `matrix.trinity.sers_request.v1` request accepts an optional
`omega_fqfmu.quadrupoles` mapping with:

- `static_bohr5`: positive static atomic quadrupole susceptibility;
- `polarizability_bohr5`: [real, imaginary] pairs at the laser and each Stokes
  wavelength, in the same order as the molecular modes.

The `matrix.trinity.metal_response.v1` scan accepts the same mapping, with one
complex value per scan wavelength. `print_multipoles` in a SERS request includes
the complex atomic quadrupoles and their Gaussian radius. A zero quadrupole
response recovers the original charge/dipole calculation exactly.

Run the SERS request with:

```sh
python -m matrix_trinity.sers request.json --output spectrum.json
```

## Numerical qualification

Oracle, x86-64 Linux, two threads: 17 tests passed. They cover independent
Gaussian derivatives, quadrupole self-energy normalization, reciprocal couplings,
cached/tiled and direct/iterative equality, rotation/translation covariance,
zero-quadrupole closure, native atomic-moment/field-operator closure, and ordinary
SERS and metal-scan requests. The completed Ag20/Au20 tests reuse the same fixed
molecule, tensors, damping and probe position for all four bands. Ten ordinary
SERS requests pass; selected module-CLI outputs are identical to the API results.

`verification.json` reports the band areas, enhancements and normalized ratios.
The band-1 enhancement changes from 8.4096 to 8.3619 for XTB Ag and from 10.6968
to 10.8495 for XTB Au. The classical changes are 5.8383 to 5.8727 and 9.7661 to
9.7677. Quadrupoles alone therefore do not close the local-field difference from
DFT. Nuclear parameters, molecular Raman tensors and all fitted optical
parameters remain unchanged.
