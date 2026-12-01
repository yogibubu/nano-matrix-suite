from __future__ import annotations

from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np

from matrix_xtb.gfnff_curvature import (
    ANGSTROM_TO_BOHR,
    GFNFFTopologyCurvatures,
)


def _record(payload: bytes) -> bytes:
    marker = struct.pack("<i", len(payload))
    return marker + payload + marker


def _fortran_bytes(*arrays: np.ndarray) -> bytes:
    return b"".join(np.asarray(array).tobytes(order="F") for array in arrays)


def _write_topology(path: Path, coordinates_angstrom: np.ndarray) -> float:
    natoms = 4
    header = np.asarray([3, natoms], dtype="<i8")
    counts = np.asarray([3, 2, 1, 0, 0, 0, 0, 1, 1, 1], dtype="<i4")
    allocations = np.asarray([3, 3, 2, 1, 0, 0], dtype="<i4")
    bonds = np.asarray([[1, 2], [2, 3], [3, 4]], dtype="<i4").T
    angles = np.asarray([[2, 1, 3], [3, 2, 4]], dtype="<i4").T
    torsions = np.asarray([[1, 2, 3, 4, 2]], dtype="<i4").T
    integers = _fortran_bytes(
        np.zeros((20, natoms), dtype="<i4"),
        np.zeros(natoms * (natoms + 1) // 2, dtype="<i4"),
        bonds,
        angles,
        torsions,
        np.zeros((3, 1000 * natoms), dtype="<i4"),
        np.ones(natoms, dtype="<i4"),
        np.zeros(natoms, dtype="<i4"),
        np.zeros((2, natoms * (natoms + 1) // 2), dtype="<i4"),
        np.zeros((3, 0), dtype="<i4"),
        np.zeros((natoms, 1), dtype="<i4"),
        np.zeros(1, dtype="<i4"),
        np.zeros((2, 0), dtype="<i4"),
        np.zeros((0, 0), dtype="<i4"),
        np.zeros(0, dtype="<i4"),
        np.zeros(3, dtype="<i4"),
    )
    xyz_bohr = np.asarray(coordinates_angstrom, dtype=float) * ANGSTROM_TO_BOHR
    phi0 = GFNFFTopologyCurvatures._dihedral(xyz_bohr, (1, 2, 3, 4))
    bond_parameters = np.asarray(
        [[-0.1, 0.5, -0.2], [-0.1, 0.4, -0.25], [-0.1, 0.3, -0.3]],
        dtype="<f8",
    ).T
    angle_parameters = np.asarray(
        [[np.pi / 2.0, 0.4], [2.0, 0.3]], dtype="<f8"
    ).T
    torsion_parameters = np.asarray([[phi0, 0.03]], dtype="<f8").T
    trailing = np.zeros(
        10 * natoms + 2 * (natoms * (natoms + 1) // 2), dtype="<f8"
    )
    reals = _fortran_bytes(
        bond_parameters,
        angle_parameters,
        torsion_parameters,
        trailing,
    )
    path.write_bytes(
        _record(header.tobytes())
        + _record(counts.tobytes())
        + _record(allocations.tobytes())
        + _record(integers)
        + _record(reals)
    )
    return phi0


def test_gfnff_topology_supplies_analytic_local_primitive_curvatures(tmp_path):
    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.4, 1.0, 0.0], [2.0, 1.2, 0.8]]
    )
    topology_path = tmp_path / "gfnff_topo"
    _write_topology(topology_path, coordinates)
    topology = GFNFFTopologyCurvatures.from_file(topology_path)
    primitives = (
        SimpleNamespace(function="R", atoms=(1, 2)),
        SimpleNamespace(function="A", atoms=(1, 2, 3)),
        SimpleNamespace(function="D", atoms=(1, 2, 3, 4)),
    )

    curvatures, matched = topology.primitive_curvatures(primitives, coordinates)

    assert topology.version == 3
    assert topology.natoms == 4
    assert matched == {"R": 1, "A": 1, "D": 1}
    assert np.allclose(
        curvatures,
        [
            0.2 * ANGSTROM_TO_BOHR**2,
            0.8,
            4.0 * 0.03,
        ],
    )


def test_gfnff_torsion_curvature_sums_all_outer_atom_terms(tmp_path):
    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.4, 1.0, 0.0], [2.0, 1.2, 0.8]]
    )
    topology_path = tmp_path / "gfnff_topo"
    _write_topology(topology_path, coordinates)
    topology = GFNFFTopologyCurvatures.from_file(topology_path)
    duplicated = GFNFFTopologyCurvatures(
        natoms=topology.natoms,
        version=topology.version,
        bonds=topology.bonds,
        angles=topology.angles,
        torsions=np.vstack((topology.torsions, topology.torsions)),
        bond_parameters=topology.bond_parameters,
        angle_parameters=topology.angle_parameters,
        torsion_parameters=np.vstack(
            (topology.torsion_parameters, topology.torsion_parameters)
        ),
    )

    curvatures, _matched = duplicated.primitive_curvatures(
        (SimpleNamespace(function="D", atoms=(1, 2, 3, 4)),),
        coordinates,
    )

    assert np.allclose(curvatures, [2.0 * 4.0 * 0.03])


def test_gfnff_linear_angle_uses_theta_space_curvature(tmp_path):
    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.4, 1.0, 0.0], [2.0, 1.2, 0.8]]
    )
    topology_path = tmp_path / "gfnff_topo"
    _write_topology(topology_path, coordinates)
    topology = GFNFFTopologyCurvatures.from_file(topology_path)
    angle_parameters = topology.angle_parameters.copy()
    angle_parameters[0] = (np.pi, 0.4)
    linear_topology = GFNFFTopologyCurvatures(
        natoms=topology.natoms,
        version=topology.version,
        bonds=topology.bonds,
        angles=topology.angles,
        torsions=topology.torsions,
        bond_parameters=topology.bond_parameters,
        angle_parameters=angle_parameters,
        torsion_parameters=topology.torsion_parameters,
    )

    curvatures, matched = linear_topology.primitive_curvatures(
        (SimpleNamespace(function="L", atoms=(1, 2, 3)),),
        coordinates,
    )

    assert matched == {"R": 0, "A": 1, "D": 0}
    assert np.allclose(curvatures, [0.8])
