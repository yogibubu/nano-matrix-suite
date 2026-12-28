# Local torsions and the conditional vibrational bath

SMITH defines internal rotations from covalent connectivity, geometry and
masses before GF solves the remaining normal modes. No harmonic frequency or
normal-mode overlap selects the rotor. This API supports one or several bridge
rotors; a ring requires an explicit constrained ring representation.

## Construction

Let `T` contain the Cartesian velocities of rigid relative fragment rotations
about the selected bonds, after removing overall translation and rotation.
For the diagonal Cartesian mass matrix `M`, SMITH constructs

```
I = T.T @ M @ T
B_phi = inverse(I) @ T.T @ M
```

Thus `B_phi @ T = identity`. The full inertia matrix is retained for several
rotors. These geometric phase covectors are expressed as frozen combinations
of the available internal primitives. Additional fixed coordinates, such as
reaction progress, are made invariant to those relative rotations. The
remaining independent internal coordinates span the conditional SAM sector.

The nonlinear inverse keeps the local phases fixed at finite SAM displacements.
At the reference geometry, its SAM tangent is mass-orthogonal to the rotor
tangents. A finite rigid rotation of each top must change its own local phase
only. Both rank and this finite test are checked when constructing a section.

## Shared API

```python
from matrix_smith import build_local_torsion_section
from matrix_gf import conditional_internal_modes, acquire_conditional_internal_field

section = build_local_torsion_section(
    definition, xyz_angstrom, masses_amu,
    central_bonds=[(1, 2)],  # one-based; omit for automatic bridge detection
    fixed_cartesian_covectors=reaction_covectors,  # omit at a minimum
)
geometry = section.realization(cache_directory)
xyz, first, second = geometry(zeros)
modes = conditional_internal_modes(
    gradient_hartree_per_angstrom, hessian_hartree_per_angstrom2,
    first, second, masses_amu, section.sam_indices,
)
sam_geometry = modes.realization(geometry)
field = acquire_conditional_internal_field(
    cartesian_jet, sam_geometry, len(modes.frequencies_cm), masses_amu,
)
```

`zeros` has the full internal dimension. The Cartesian callback returns energy,
gradient and Hessian in hartree and angstrom units. The acquired potential
tensors are in hartree, compatible with TRINITY's `SonicVPT2Input`; `G/G1/G2`
use its bohr convention and `scalar` is in cm⁻¹. The conditional Hessian is
`J.T H J + gradient · second`, including the nonstationary curvature term.
The conditional metric is `inverse(J.T M J)`, calculated after fixing the
local torsions. Negative eigenvalues retain their signs.

The derivative owner acquires all cubics and paired quartics with two prescribed
steps and Richardson extrapolation. Four-distinct quartics are explicitly
assigned a model value of zero; no other missing or nonfinite derivative is
silently completed. The caller remains responsible for its approved source
acquisition budget and compute-host policy.

`section.displacement_kernel()` supplies the actual local phase and analytic
Cartesian first/second derivatives to scalar-potential consumers. It is a local
constraint, not a replacement for the global periodic rotor angle. DVR uses
the physical relative fragment rotation and the existing fitted periodic
potential. No new angular observations are needed for the geometric section.

## Scope of validation

The ethane validation uses the original PES-2019, archived IRC geometries and
the existing TS/reactant Fourier fits and DVR spectra. It recomputes conditional
SAM fields, including metric derivatives and HDCPT2 fundamentals, on Mac Studio.
No source IRC center or DVR angle is added. Results are recorded in
`docs/reports/ethane_local_torsion_20261026`.

Geometric orthogonality at the reference does not establish global separation
of the torsion and vibrations. Potential coupling and coordinate-dependent
mixed kinetic terms away from that reference require the existing TRINITY
torsional-bath treatment when appreciable. Complete rate validation requires
a TS core, reactant statistics and reaction-path fields in this same local
representation; old normal-mode fields cannot be relabeled or mixed with it.
