# Bowman Q_im path

The production implementation is shared by SMITH, LINK and LOCK:

- SMITH derives the mass-normalized coordinate and its ORACLE symmetry characters;
- LINK performs the constrained electronic-structure optimization;
- LOCK consumes the resulting potential, rotational tensors and dipole surface.

It implements the transition-vector path described by:

- Y. Wang and J. M. Bowman, *One-dimensional tunneling calculations in the imaginary-frequency, rectilinear saddle-point normal mode*, J. Chem. Phys. **129**, 121103 (2008), DOI: [10.1063/1.2978230](https://doi.org/10.1063/1.2978230).
- Y. Wang and J. M. Bowman, *Mode-specific tunneling using the Qim path*, J. Chem. Phys. **139**, 154303 (2013), DOI: [10.1063/1.4824713](https://doi.org/10.1063/1.4824713).
- C. Qu, A. Nandi, P. L. Houston, and J. M. Bowman, *Tests Demonstrate the Accuracy of the Qim-Reaction Path Hamiltonian for Double-Well Tunneling Splittings for H-Atom Transfer*, J. Phys. Chem. A, DOI: [10.1021/acs.jpca.6c01085](https://doi.org/10.1021/acs.jpca.6c01085).

The workflow is:

1. mass-weight the transition-state Hessian and select its imaginary-frequency eigenvector;
2. normalize the vector in the atomic-mass metric and define `Qim` in
   `angstrom_sqrt_amu`;
3. construct a mass-orthonormal transverse basis;
4. optimize the saddle-nearest grid point and continue independently along
   the positive and negative branches with bounded L-BFGS-B steps;
5. checkpoint each point and resume completed branches after interruption;
6. sample energy and, when requested, the QM dipole and uncertainty metadata;
7. convert the converged artifact directly to a LOCK surface. The universal
   kinetic coefficient is derived from the coordinate units; no kinetic input
   is requested from the user.

The QM evaluator remains an injected resident LINK session, so GFN2, xTB,
ORCA or another backend can be used without duplicating optimization logic.

## LINK and Keymaker mode

LINK owns the constrained optimization through `matrix_link.qim_optimizer`. The
Keymaker tunneling requests select `scan_mode: "qim-link"`. The primary input
is a `transition_state_handoff` directory or an input with role
`link_transition_state`; LINK reads its certified final Cartesian Hessian,
SMITH constructs Qim, and Keymaker writes both `qim_path_result.json` and the
ready-to-solve `qim_lock_surface.npz` artifact.

`reference_xyzin` and optional `q_values` complete the request. Manual
`transition_hessian` and `transition_vector` inputs remain compatibility paths.
`sample_dipole: true` requires a backend evaluation that exposes the molecular
dipole. Each isotopologue rebuilds its mass-normalized coordinate, repeats the
relaxation, constructs its rotational tensors, and is solved with the same LOCK
policy. Correlated surface covariance can be propagated reproducibly through a
caller-supplied production LOCK solve.
