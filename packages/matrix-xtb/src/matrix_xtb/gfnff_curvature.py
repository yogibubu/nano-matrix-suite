"""Analytic primitive curvatures from a resident libxtb GFN-FF topology.

The libxtb 6.5 topology restart is written while the GFN-FF calculator is
constructed.  It contains the molecule-specific bond, bend, and torsion
parameters used by the energy kernel.  Reading those parameters avoids both
an unrelated Berny/Swart model and numerical differentiation of gradients.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Iterable

import numpy as np


ANGSTROM_TO_BOHR = 1.8897261254578281
_CURVATURE_FLOOR = 1.0e-4


def _fortran_records(path: Path) -> tuple[bytes, ...]:
    payload = path.read_bytes()
    records: list[bytes] = []
    offset = 0
    while offset < len(payload):
        if offset + 4 > len(payload):
            raise ValueError("truncated GFN-FF topology record marker")
        size = struct.unpack_from("<i", payload, offset)[0]
        offset += 4
        if size < 0 or offset + size + 4 > len(payload):
            raise ValueError("invalid GFN-FF topology record size")
        record = payload[offset : offset + size]
        offset += size
        trailing = struct.unpack_from("<i", payload, offset)[0]
        offset += 4
        if trailing != size:
            raise ValueError("GFN-FF topology record markers disagree")
        records.append(record)
    return tuple(records)


def _take(
    values: np.ndarray,
    offset: int,
    shape: tuple[int, ...],
) -> tuple[np.ndarray, int]:
    count = int(np.prod(shape, dtype=np.int64))
    stop = offset + count
    if stop > values.size:
        raise ValueError("truncated GFN-FF topology array")
    return values[offset:stop].reshape(shape, order="F").copy(), stop


@dataclass(frozen=True)
class GFNFFTopologyCurvatures:
    """Molecule-specific GFN-FF local potential and topology parameters."""

    natoms: int
    version: int
    bonds: np.ndarray
    angles: np.ndarray
    torsions: np.ndarray
    bond_parameters: np.ndarray
    angle_parameters: np.ndarray
    torsion_parameters: np.ndarray

    @classmethod
    def from_file(cls, path: Path | str) -> "GFNFFTopologyCurvatures":
        """Read the libxtb-6.5 unformatted ``gfnff_topo`` restart."""

        records = _fortran_records(Path(path))
        if len(records) != 5:
            raise ValueError(
                "unsupported GFN-FF topology restart layout; expected libxtb-6.5"
            )
        header = np.frombuffer(records[0], dtype="<i8")
        counts = np.frombuffer(records[1], dtype="<i4")
        allocations = np.frombuffer(records[2], dtype="<i4")
        if header.shape != (2,) or counts.shape != (10,) or allocations.shape != (6,):
            raise ValueError("invalid GFN-FF topology restart header")
        version, natoms = (int(value) for value in header)
        (
            nbond,
            nangles,
            ntorsions,
            _nhydrogen,
            _nacceptors,
            nhalogens,
            _nbatm,
            _nfragments,
            _nsystems,
            maxsystems,
        ) = (int(value) for value in counts)
        (
            nbond_alloc,
            nbond_parameter_alloc,
            nangle_alloc,
            ntorsion_alloc,
            nhbond_pairs,
            max_hbond_acceptors,
        ) = (int(value) for value in allocations)
        if natoms <= 0 or min(nbond, nangles, ntorsions) < 0:
            raise ValueError("invalid GFN-FF topology dimensions")

        integer_values = np.frombuffer(records[3], dtype="<i4")
        position = 0
        _neighbors, position = _take(integer_values, position, (20, natoms))
        _bond_pairs, position = _take(
            integer_values, position, (natoms * (natoms + 1) // 2,)
        )
        bonds, position = _take(integer_values, position, (2, nbond_alloc))
        angles, position = _take(integer_values, position, (3, nangle_alloc))
        torsions, position = _take(integer_values, position, (5, ntorsion_alloc))
        _batm, position = _take(integer_values, position, (3, 1000 * natoms))
        _fragments, position = _take(integer_values, position, (natoms,))
        _hydrogen_atoms, position = _take(integer_values, position, (natoms,))
        _hydrogen_pairs, position = _take(
            integer_values, position, (2, natoms * (natoms + 1) // 2)
        )
        _halogen_pairs, position = _take(integer_values, position, (3, nhalogens))
        _spin_systems, position = _take(integer_values, position, (natoms, maxsystems))
        _spin_counts, position = _take(integer_values, position, (maxsystems,))
        _hbond_ah, position = _take(integer_values, position, (2, nhbond_pairs))
        _hbond_b, position = _take(
            integer_values, position, (max_hbond_acceptors, nhbond_pairs)
        )
        _hbond_bn, position = _take(integer_values, position, (nhbond_pairs,))
        _hbond_count, position = _take(integer_values, position, (nbond_alloc,))
        if position != integer_values.size:
            raise ValueError("unconsumed GFN-FF integer topology data")

        real_values = np.frombuffer(records[4], dtype="<f8")
        position = 0
        bond_parameters, position = _take(
            real_values, position, (3, nbond_parameter_alloc)
        )
        angle_parameters, position = _take(real_values, position, (2, nangle_alloc))
        torsion_parameters, position = _take(
            real_values, position, (2, ntorsion_alloc)
        )
        # Validate the complete record size even though the initial Hessian
        # consumes only the local valence fields above.
        trailing_count = (
            3 * natoms
            + natoms * (natoms + 1) // 2
            + natoms
            + 3 * natoms
            + natoms * (natoms + 1) // 2
            + 3 * natoms
        )
        position += trailing_count
        if position != real_values.size:
            raise ValueError("unconsumed GFN-FF real topology data")

        return cls(
            natoms=natoms,
            version=version,
            bonds=np.asarray(bonds[:, :nbond].T, dtype=np.int64),
            angles=np.asarray(angles[:, :nangles].T, dtype=np.int64),
            torsions=np.asarray(torsions[:, :ntorsions].T, dtype=np.int64),
            bond_parameters=np.asarray(bond_parameters[:, :nbond].T, dtype=float),
            angle_parameters=np.asarray(angle_parameters[:, :nangles].T, dtype=float),
            torsion_parameters=np.asarray(
                torsion_parameters[:, :ntorsions].T, dtype=float
            ),
        )

    @staticmethod
    def _angle(coordinates_bohr: np.ndarray, atoms: tuple[int, int, int]) -> float:
        left, center, right = (value - 1 for value in atoms)
        first = coordinates_bohr[left] - coordinates_bohr[center]
        second = coordinates_bohr[right] - coordinates_bohr[center]
        denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
        if denominator <= np.finfo(float).tiny:
            raise ValueError("degenerate GFN-FF bend")
        cosine = float(np.clip(first @ second / denominator, -1.0, 1.0))
        return float(np.arccos(cosine))

    @staticmethod
    def _dihedral(
        coordinates_bohr: np.ndarray, atoms: tuple[int, int, int, int]
    ) -> float:
        first, second, third, fourth = (value - 1 for value in atoms)
        first_bond = coordinates_bohr[second] - coordinates_bohr[first]
        central_bond = coordinates_bohr[third] - coordinates_bohr[second]
        last_bond = coordinates_bohr[fourth] - coordinates_bohr[third]
        first_normal = np.cross(first_bond, central_bond)
        second_normal = np.cross(central_bond, last_bond)
        first_norm = float(np.linalg.norm(first_normal))
        second_norm = float(np.linalg.norm(second_normal))
        if min(first_norm, second_norm) <= np.finfo(float).tiny:
            raise ValueError("degenerate GFN-FF torsion")
        cosine = float(
            np.clip(first_normal @ second_normal / (first_norm * second_norm), -1.0, 1.0)
        )
        # This deliberately follows libxtb-6.5 valijklff: GFN-FF's proper
        # torsion is the unsigned angle between the two plane normals.
        return float(np.arccos(cosine))

    def primitive_curvatures(
        self,
        primitives: Iterable[object],
        coordinates_angstrom: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, int]]:
        """Return the positive local GFN-FF curvature for each SMITH primitive.

        Proper torsions are accumulated by central bond.  This is the exact
        local-coordinate collapse of the ``n_i n_j`` individual GFN-FF
        torsions and prevents multiple torsions from being assigned a single
        Fourier amplitude.
        """

        xyz = np.asarray(coordinates_angstrom, dtype=float) * ANGSTROM_TO_BOHR
        if xyz.shape != (self.natoms, 3) or np.any(~np.isfinite(xyz)):
            raise ValueError("coordinates do not match the GFN-FF topology")

        bond_curvatures: dict[tuple[int, int], float] = {}
        for atoms, parameters in zip(
            self.bonds, self.bond_parameters, strict=True
        ):
            key = tuple(sorted((int(atoms[0]), int(atoms[1]))))
            exponent = float(parameters[1])
            amplitude = float(parameters[2])
            # E=A exp[-a (r-r0)^2]; at its GFN-FF reference distance,
            # d2E/dr2=-2*a*A in Eh/bohr2.  Convert to Eh/angstrom2.
            value = -2.0 * exponent * amplitude * ANGSTROM_TO_BOHR**2
            bond_curvatures[key] = max(value, _CURVATURE_FLOOR)

        angle_curvatures: dict[tuple[int, int, int], float] = {}
        for atoms, parameters in zip(
            self.angles, self.angle_parameters, strict=True
        ):
            center, left, right = (int(value) for value in atoms)
            key = (center, *sorted((left, right)))
            theta0, force = (float(value) for value in parameters)
            # libxtb switches exactly linear references to
            # E=k*(theta-theta0)^2; all other angles use
            # E=k*(cos(theta)-cos(theta0))^2.
            if np.pi - theta0 < 1.0e-6:
                value = 2.0 * force
            else:
                value = 2.0 * force * np.sin(theta0) ** 2
            angle_curvatures[key] = max(float(value), _CURVATURE_FLOOR)

        torsion_curvatures: dict[tuple[int, int], float] = {}
        for atoms, parameters in zip(
            self.torsions, self.torsion_parameters, strict=True
        ):
            first, second, third, fourth, periodicity = (
                int(value) for value in atoms
            )
            if periodicity <= 0:
                continue
            phi0, amplitude = (float(value) for value in parameters)
            phi = self._dihedral(xyz, (first, second, third, fourth))
            value = (
                periodicity**2
                * amplitude
                * np.cos(periodicity * (phi - phi0))
            )
            key = tuple(sorted((second, third)))
            torsion_curvatures[key] = torsion_curvatures.get(key, 0.0) + float(value)

        output: list[float] = []
        matched = {"R": 0, "A": 0, "D": 0}
        for primitive in primitives:
            function = str(getattr(primitive, "function", "")).upper()
            atoms = tuple(int(value) for value in getattr(primitive, "atoms", ()))
            if function == "R" and len(atoms) == 2:
                value = bond_curvatures[tuple(sorted(atoms))]
            elif function in {"A", "L"} and len(atoms) >= 3:
                left, center, right = atoms[:3]
                value = angle_curvatures[(center, *sorted((left, right)))]
            elif function == "D" and len(atoms) >= 4:
                value = torsion_curvatures[tuple(sorted((atoms[1], atoms[2])))]
            else:
                raise KeyError(f"GFN-FF has no local curvature for {function}/{atoms}")
            output.append(max(float(value), _CURVATURE_FLOOR))
            matched[function if function in matched else "A"] += 1
        values = np.asarray(output, dtype=float)
        if np.any(~np.isfinite(values)) or np.any(values <= 0.0):
            raise FloatingPointError("invalid GFN-FF primitive curvature")
        return values, matched


__all__ = ["GFNFFTopologyCurvatures"]
