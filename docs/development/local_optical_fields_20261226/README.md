# Induced atomic multipoles and the published atomistic response

Reuse check: the existing `matrix_trinity.omega_fqfmu.omega_fqfmu_fields`
contains the original fluctuating-charge/fluctuating-dipole numerical model.
Its matrix-free route is owned by `omega_matrixfree`; its intensity conversion
is owned by `sers.sers_stokes_lines`. The existing GFN2 cumulative atomic moments
supply complex charges, dipoles and traceless quadrupoles from an induced AO
density. The missing general operations were a point-field evaluation including
these quadrupoles and published material presets. Both are added without changing
the established omegaFQFmu response kernel or default parameters.

`multipolar_field.atomic_multipole_field` handles complex multipoles and leading
frequency/response axes. Its quadrupole convention is Theta = integral rho(3rr-
r^2 I)/2, the convention of the existing cumulative atomic moments. Consequently
V_Theta = r.Theta.r/r^5 and E_Theta = 5r(r.Theta.r)/r^7-2Theta.r/r^5. Molecular and
probe coordinates, moments and kernels use atomic units. Coincident point probes
and nonsymmetric/nontraceless quadrupoles are rejected.

`omega_fqfmu.published_material` supplies Ag/Au values from Giovannini et al., ACS
Photonics 9, 3025 (2022), SI Table S3, DOI 10.1021/acsphotonics.2c00761.s001.
It returns a fresh dictionary and still requires the bulk optical constants as
explicit input. The comparison uses Johnson–Christy measured constants, DOI
10.1103/PhysRevB.6.4370. The published material relaxation times are retained;
they are distinct from the fixed quantum-response damping of 0.0037 hartree.
No physical parameter is adjusted in this comparison.

The compute-host tests check finite-charge asymptotic convergence, complex
rotational/translation covariance, response-axis batching, invalid quadrupoles,
known one-site behavior, direct/matrix-free agreement (also for existing dielectric
cores), and the unchanged material values. All seven tests pass. The independent
DFT controls preserve its archived polarizability, total induced charge and dipole,
and its exact Coulomb far-field limit. The comparison holds the geometry, molecular
Raman tensor, location and polarizations fixed, with no electronic contact or
molecular backreaction. It tests twenty-atom clusters, not a bulk experimental
substrate. `comparison.json` records both channels and all four molecular bands.
