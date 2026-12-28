# Spatial SERS, reciprocal polarization and dielectric interiors

The implementation extends existing owners rather than introducing a second
metal solver. Native Gaussian multipole and ellipsoid kernels remain in C++.

- `pyscf_response.atomic_displacement_raman_tensors` contracts Cartesian complex
  polarizability derivatives with supplied molecular coordinate tangents. The
  sum over displaced atoms reconstructs the complete normal derivative.
- `sers.run_sers_protocol` accepts `raman_tensors` records with schema
  `matrix.trinity.raman_tensors.v1`, complex pairs, harmonic units
  `angstrom^2/sqrt(amu)`, laser/damping and positive mode IDs. Optional
  `site_raman` supplies the site tensors, identical mode ordering, optical
  conditions and probe positions. Reconstruction of the total tensor is required.
  The existing signed-displacement and transition-surface inputs remain available.
- `optical_feedback.solve_feedback` eliminates the complete metal/boundary
  response from a coupled molecular-transition system. It now includes direct
  molecule--core couplings and the same boundary factors used by the existing
  sphere or EPOC ellipsoid. The original matrix-free metal owner supplies the
  unmodified operator and its diagonal for iterative solves.
- `transition_core_couplings` projects neutral molecular transition densities
  using the same optical-boundary owner. Points inside the dielectric interior
  are rejected, not removed. Explicit metal sites must lie outside that interior.

Molecular energies, dipoles and electrostatic coupling matrices must be supplied
from one consistent reference. This electrostatic feedback does not implement
inter-subsystem electron transfer. Atomic displacement sampling is an
approximation to a nonuniform optical potential, not an exact spatial partition
of the molecular electronic response.

## Verification

On Oracle (Linux x86-64), 13 tests pass with both the NumPy reference and the
compiled C++ kernels. No electronic SCF or displaced job was started. Controls
include an independently assembled full molecule/metal/boundary block matrix,
two frequency branches, direct/iterative agreement, sphere and ellipsoid,
zero-coupling recovery, coherent uniform-field closure, and a source-independent
SERS request with mismatched-position rejection. These certify the algebra and
integration, not new pyridine spectra. Production Ag/Au electronic jobs are
unchanged.

## Literature distinction

Lafiosca et al., JCTC 2023, 19, 3616--3633, DOI 10.1021/acs.jctc.3c00177,
already include reciprocal molecular/substrate polarization and a spatially
varying substrate potential. These effects are not claimed as new physics here.
The present extension connects the existing TRINITY routes and external Raman
tensors with spherical/ellipsoidal optical interiors. Barlini and Giovannini,
arXiv:2612.38686v1, provide the analytical damped-Raman context in eT; their
analytical-versus-finite-difference timing is not the same benchmark as the
complete electronic-action acceleration reported here.
