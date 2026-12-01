# Shared molecular surfaces for SATI/TRINITY and LOCK

## Contract and ownership

`matrix_core.molecular_surface` defines `matrix.core.molecular_surface.v1`.
One immutable artifact contains the sampled geometries, electronic states,
energies, optional Cartesian gradients and Hessians, and named properties.
SATI/TRINITY and LOCK consume the same artifact and retain their respective
spectroscopic and kinetic models. Packaging arrays does not launch calculations
or fit a field. Existing CSV/XYZ handoffs remain supported.

The contract records atom identity and order, atomic numbers, isotope masses,
charge, coordinate axes, electronic-state identifiers, energy reference,
Cartesian frame, and producer/source provenance. A Cartesian frame identifier
must identify both orientation and origin, continuously across the grid.
Dipoles refer to that origin. Changing the frame requires consistently
transforming every Cartesian tensor before creating the artifact.

| Channel | Shape after grid axes | Unit |
| --- | --- | --- |
| Geometry | `(atom, 3)` | angstrom |
| Energy | scalar | hartree |
| Cartesian gradient | `(atom, 3)` | hartree/bohr |
| Cartesian Hessian | `(3*atom, 3*atom)` | hartree/bohr^2 |
| Dipole | `(3,)` | e*bohr or debye |
| Polarizability | `(3, 3)` | bohr^3 |

Axes are strictly increasing, with explicit radian, angstrom or dimensionless
units. Periodic axes exclude the repeated endpoint. Tensors use C order, with
coordinate axes in declared order. A property named `energies`, `gradients`,
`hessians` or `geometries` is rejected to prevent channel ambiguity.
Absent derivatives/properties stay absent; access raises an explicit error.
Additional properties declare their own units and frame; invariant components
can use the `scalar` frame.

## Produce one artifact from computed arrays

The following example assumes `phi`, `xyz`, `energy`, `gradient`, `hessian`,
`dipole`, `atom_ids`, `atomic_numbers`, and `masses` already contain computed
data on the same one-dimensional torsional grid. `phi` is uniform, has at least
three nodes, and samples one endpoint-exclusive period. No values are inferred.

```python
from math import tau
from matrix_core.molecular_surface import (
    SurfaceCoordinate, SurfaceTensor, create_molecular_surface,
    write_molecular_surface,
)

frame = "calculation-42:continuous-cartesian:origin-input"
surface = create_molecular_surface(
    identifier="calculation-42:torsion",
    atom_ids=atom_ids,
    atomic_numbers=atomic_numbers,
    masses_amu=masses,
    charge=0,
    coordinates=(SurfaceCoordinate("phi", tuple(phi), "radian", period=tau),),
    geometries_angstrom=xyz,
    electronic_states={"S0": {
        "energies_hartree": energy,
        "gradients_hartree_per_bohr": gradient,
        "hessians_hartree_per_bohr2": hessian,
        "properties": {
            "dipole": SurfaceTensor.from_nested(dipole, unit="e*bohr", frame=frame),
        },
    }},
    cartesian_frame=frame,
    energy_reference="calculation-42:absolute-electronic-energy",
    provenance={"producer": "calculation-42", "source_identifier": "scan-42"},
)
write_molecular_surface("surface.json", surface)
```

`write_molecular_surface` publishes an atomic JSON envelope containing the
canonical SHA-256 digest. `read_molecular_surface` verifies the digest and typed
cross-array contract, rejects duplicate keys/nonfinite values/unknown fields,
and defaults to a 128 MiB input budget. The accompanying formal schema is
`matrix_core/schemas/molecular-surface-v1.schema.json`. Large/binary storage is
outside this version. The digest identifies content; it does not authenticate
its producer or certify physical accuracy.

## Consume the same artifact

```python
from matrix_trinity.shared_surface import open_trinity_surface
from matrix_trinity.lock_handoff import build_lock_surface_from_shared_surface

# Supply the chosen absolute energy origin explicitly, in hartree.
view = open_trinity_surface(
    "surface.json", electronic_state="S0", reference_energy_hartree=energy_origin,
)
raw_gradient = view.samples("gradients")  # read-only, original sample units
energies_cm = view.potential_cm(query_coordinates)  # (point, coordinate) input

lock_model = build_lock_surface_from_shared_surface(
    "surface.json", electronic_state="S0", reference_energy_hartree=energy_origin,
    out="lock-surface.npz",  # omit to return a LAMRotationSurface
)
```

LOCK also exposes this through
`matrix_rovib.shared_surface.lock_surface_from_molecular_surface` without
requiring the TRINITY package. Both consumers accept an in-memory
`MolecularSurface` as well as its file. Provenance retains the source digest,
state and energy origin.

TRINITY uses explicit multilinear interpolation, wraps declared periodic
coordinates, and rejects nonperiodic extrapolation. Cartesian derivatives are
available as original samples, not as derivatives of the interpolated energy.
Property interpolation is explicit through `view.property_values(name, q)`.

LOCK delegates to its existing Cartesian LAM metric construction for one or
two uniform axes with at least three nodes. It preserves the declared
orientation (`align=False`), centres geometries at the isotope mass centre,
converts dipoles to atomic units, and translates charged-species dipoles to
that centre. Energies become MHz relative to the explicit origin. Symmetry,
nuclear-spin weights and permutation-inversion contracts are forwarded to
the existing owner. Unused gradients, Hessians and properties remain available
in the original artifact.

## SATI modal solver boundary

`solve_shared_surface_ground_state(view, **settings)` delegates to the existing
local SATI variational solver only for `LINEAR_CARTESIAN_MODAL` surfaces. These
must additionally provide `reference_geometry_angstrom`,
`modal_displacements_angstrom` with shape `(coordinate, atom, 3)`, and positive
`frequency_cm` on each nonperiodic dimensionless axis. Displacements correspond
to unit dimensionless modal coordinates. The adapter checks mass-weighted mode
orthonormality and every sampled geometry against the declared linear embedding.

`INTERNAL_PATH` surfaces can be sampled through the view and used by LOCK, but
cannot enter SATI's constant-diagonal modal kinetic solver. Solver queries must
remain inside the sampled domain; no tails or extrapolation are added. Box,
grid and harmonic-basis convergence require independent numerical qualification.
Diagnostics identify interpolated samples and explicitly set
`direct_native_evaluations=False` and `physical_accuracy_certified=False`.

This implementation provides Python APIs. It does not register a new KEYMAKER
calculation protocol or certify electronic-state tracking, scientific Hessian
accuracy, frame continuity, or spectroscopic convergence.
