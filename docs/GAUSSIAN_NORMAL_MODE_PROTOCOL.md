# Gaussian normal-mode conversion protocol

Protocol identifier: `matrix.gaussian.normal_modes.v1`

Gaussian `Vib-Modes` arrays and printed normal-coordinate tables contain
Cartesian displacement vectors. They are not MATRIX mass-weighted normal
coordinates and must never be divided directly by the square roots of the
atomic masses.

For each Gaussian Cartesian row `L_i`, MATRIX constructs

`Q_i = M^(1/2) L_i / ||M^(1/2) L_i||`,

where `M` is the diagonal atomic-mass matrix. The resulting rows must satisfy
`Q Q^T = I` within `1e-6`. Failure is terminal and occurs before displaced
inputs are generated. Cartesian displacements for a mass-weighted step are
subsequently obtained only as `M^(-1/2) Q_i Delta q`.

The FCHK conversion is implemented once by
`matrix_gaussian.gaussian_cartesian_modes_to_mass_weighted`. Printed Gaussian
log modes are rounded for display and are never promoted into this strict
protocol; Gaussian-log promotion diagonalizes the unrounded Cartesian Hessian
instead. LINK's modal-Hessian planner independently checks the mass-weighted
Gram matrix before constructing its point set.

Keymaker uses `matrix.link.mass_weighted_normal_modes.v1` for every normal-mode
Hessian request. A supplied `#NORMAL_MODES` section is passed through LINK's
planner as a mandatory preflight; a lower-level field generated inside the
workflow is validated by the same planner before high-level displacements.
