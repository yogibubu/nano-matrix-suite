# Composite dipole surfaces

`evaluate_dual_level_dipole.py` takes a Gaussian harmonic output containing
`DipoleDeriv`, a rectilinear anharmonic field, the existing coordinate
derivatives, a fitted mechanical model and its saved polyads. All molecular
data and atom correspondences are explicit inputs.

The calculation replaces the first Cartesian dipole derivative, rotates both
its vector and displacement axes, and projects it onto the reference tangent.
Second and third derivatives remain those of the original rectilinear surface.
The entire property is then transformed through third order to the curvilinear
coordinates. Consequently, the curvature contributions to the higher
derivatives change with the first derivative. No experimental intensity or
empirical property scale enters this construction.

The input harmonic and anharmonic geometries can differ within the declared
shared-tangent tolerance (default 0.05 angstrom RMS); their actual residual is
recorded. This identifies their local coordinate tangents rather than Taylor
translating an entire dipole surface between minima.

Run `python benchmarks/gvpt2_rates/evaluate_dual_level_dipole.py --help` for
the required paths. Outputs include the composite `dual_level_field.npz` in
its native coordinate convention, `dipole.npz` in the final oscillator frame,
all selected transition probabilities in `comparison.npz`, and the numerical
checks and source hashes in `report.json`. Source reconstruction and physical
polar-vector symmetry are checked before contracting the transition moments.
The harmonic field, fitted factors, levels and polyads are reused unchanged.
