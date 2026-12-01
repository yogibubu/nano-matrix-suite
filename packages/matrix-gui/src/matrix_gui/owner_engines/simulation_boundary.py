"""KEYMAKER assembly adapter for versioned EPOC boundary requests."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from matrix_architect import build_solvated_ellipsoid
from matrix_chem import read_xyz_atoms_coords
from matrix_chem.topology.elements import atomic_number
from matrix_chem.topology.vdw_radii import uff_vdw_radius
from matrix_epoc.boundary import (
    ANGSTROM_TO_BOHR,
    EPOC_BOUNDARY_SCHEMA,
    boundary_signature,
    build_boundary_request,
    variable_cell_boundary_request,
)


BOUNDARY_SCHEMA = EPOC_BOUNDARY_SCHEMA


def assembled_body_geometries(
    molecules: Sequence[Mapping[str, Any]],
    *,
    packing: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, ...]:
    """Return deterministic collision-free molecular placement in angstrom."""

    return tuple(
        coordinates
        for _atoms, coordinates in assembled_molecular_instances(
            molecules, packing=packing
        )
    )


def assembled_molecular_instances(
    molecules: Sequence[Mapping[str, Any]],
    *,
    packing: Mapping[str, Any] | None = None,
) -> tuple[tuple[tuple[str, ...], np.ndarray], ...]:
    """Pack molecular vdW envelopes on a deterministic compact lattice."""

    if packing is not None and packing.get("schema") == "matrix.keymaker.solvated_ellipsoid.v1":
        instances = []
        for record in packing.get("instances", ()):
            atoms = tuple(str(value) for value in record["elements"])
            coordinates = np.asarray(record["coordinates_angstrom"], dtype=float)
            if coordinates.shape != (len(atoms), 3) or np.any(~np.isfinite(coordinates)):
                raise ValueError("frozen solvated-ellipsoid instance is invalid")
            instances.append((atoms, coordinates))
        if not instances:
            raise ValueError("frozen solvated-ellipsoid packing contains no instances")
        return tuple(instances)

    raw: list[tuple[tuple[str, ...], np.ndarray, float]] = []
    for molecule in molecules:
        xyz = Path(str(molecule.get("xyz_path", ""))).expanduser()
        atoms, coordinates, _comment = read_xyz_atoms_coords(xyz)
        atom_tuple = tuple(str(value) for value in atoms)
        centered = np.asarray(coordinates, dtype=float)
        centered -= 0.5 * (np.min(centered, axis=0) + np.max(centered, axis=0))
        radii = []
        for symbol in atom_tuple:
            number = atomic_number(symbol)
            radius = None if number is None else uff_vdw_radius(number)
            radii.append(1.8 if radius is None else float(radius))
        envelope = float(np.max(np.linalg.norm(centered, axis=1) + np.asarray(radii)))
        for _copy in range(int(molecule.get("count", 1))):
            raw.append((atom_tuple, centered.copy(), envelope))
    if not raw:
        raise ValueError("the confinement request contains no molecular geometry")
    grid_spacing = 1.5
    envelope_clearance = 0.25
    placed_centers: list[np.ndarray] = []
    placed_radii: list[float] = []
    packed: list[tuple[tuple[str, ...], np.ndarray]] = []
    for atoms, coordinates, envelope in raw:
        selected: np.ndarray | None = None
        for candidate in _lattice_candidates(grid_spacing):
            if all(
                np.linalg.norm(candidate - center) >= envelope + radius + envelope_clearance
                for center, radius in zip(placed_centers, placed_radii, strict=True)
            ):
                selected = candidate
                break
        if selected is None:
            raise RuntimeError("deterministic molecular packing did not converge")
        placed_centers.append(selected)
        placed_radii.append(envelope)
        packed.append((atoms, coordinates + selected))
    return tuple(packed)


def _lattice_candidates(spacing: float):
    yield np.zeros(3)
    shell = 1
    while shell <= 512:
        points = [
            (x, y, z)
            for x in range(-shell, shell + 1)
            for y in range(-shell, shell + 1)
            for z in range(-shell, shell + 1)
            if max(abs(x), abs(y), abs(z)) == shell
        ]
        points.sort(
            key=lambda value: (
                value[0] ** 2 + value[1] ** 2 + value[2] ** 2,
                value,
            )
        )
        for point in points:
            yield float(spacing) * np.asarray(point, dtype=float)
        shell += 1


def resolve_boundary_contract(
    boundary: Mapping[str, Any],
    molecules: Sequence[Mapping[str, Any]],
    sampler: str,
) -> dict[str, Any]:
    """Assemble molecules and delegate physical boundary construction to EPOC."""

    kind = str(boundary.get("kind", "none")).strip().lower()
    requires_anchor = solution_md_requires_fixed_solute(boundary, molecules, sampler)
    if requires_anchor and kind != "ellipsoid":
        raise ValueError(
            "solution MD requires the mandatory ARCHITECT solvated-ellipsoid "
            "construction; sphere and unconfined solution protocols are forbidden"
        )
    packing: dict[str, Any] | None = None
    boundary_request = dict(boundary)
    if requires_anchor:
        roles = _solute_and_solvent(molecules)
        if roles is None:
            raise ValueError(
                "solution MD must identify exactly one count-one solute and one "
                "solvent species (use molecule roles when counts are ambiguous)"
            )
        solute, solvent = roles
        if int(solvent.get("count", 1)) < 1:
            raise ValueError("solution MD requires at least one solvent molecule")
        try:
            solute_atoms, solute_coordinates, _comment = read_xyz_atoms_coords(
                Path(str(solute.get("xyz_path", ""))).expanduser()
            )
            solvent_atoms, solvent_coordinates, _comment = read_xyz_atoms_coords(
                Path(str(solvent.get("xyz_path", ""))).expanduser()
            )
            assembly = build_solvated_ellipsoid(
                solute_atoms,
                np.asarray(solute_coordinates, dtype=float),
                solvent_atoms,
                np.asarray(solvent_coordinates, dtype=float),
                solvent_count=int(solvent.get("count", 1)),
                shell_count=int(boundary.get("solvent_shell_count", 2)),
                end_clearance_angstrom=float(boundary.get("end_clearance_angstrom", 1.0)),
                seed=int(boundary.get("packing_seed", 61453)),
            )
            instances = [
                {
                    "role": "solute",
                    "elements": list(assembly.solute_elements),
                    "coordinates_angstrom": assembly.solute_coordinates_angstrom.tolist(),
                }
            ]
            instances.extend(
                {
                    "role": "solvent",
                    "elements": list(assembly.solvent_elements),
                    "coordinates_angstrom": coordinates.tolist(),
                }
                for coordinates in assembly.solvent_coordinates_angstrom
            )
            packing = {
                "schema": "matrix.keymaker.solvated_ellipsoid.v1",
                "owner": "ARCHITECT",
                "sha256": assembly.sha256,
                "instances": instances,
                "solute_body_indices": [0],
                "solute_pose_policy": "FIXED_INITIAL_CENTER_AND_PRINCIPAL_AXES",
                "construction": [
                    "SPHERICAL_PARENT_SOLVENT_BATH",
                    "CENTRAL_SOLUTE_VDW_CAVITY",
                    "FIXED_GEOMETRIC_CENTER_PRINCIPAL_AXIS_SOLUTE",
                    "AFFINE_CENTER_DEFORMATION_TO_ELLIPSOID",
                    "WHOLE_MOLECULE_ELLIPSOID_CLIPPING",
                ],
                "shell_count": assembly.shell_count,
                "solvent_diameter_angstrom": assembly.solvent_vdw_diameter_angstrom,
                "solvent_diameter_policy": "MOLECULAR_VDW_ENVELOPE_DESCRIPTOR_THEN_UFF",
                "end_clearance_angstrom": assembly.end_clearance_angstrom,
                "parent_sphere_radius_angstrom": assembly.parent_sphere_radius_angstrom,
                "parent_candidate_count": assembly.parent_candidate_count,
                "retained_solvent_count": assembly.retained_solvent_count,
            }
            boundary_request.update(
                {
                    "auto_dimensions": False,
                    "center_angstrom": [0.0, 0.0, 0.0],
                    "semiaxes_angstrom": assembly.semiaxes_angstrom.tolist(),
                    "rotation": np.eye(3).tolist(),
                }
            )
        except (OSError, ValueError) as exc:
            raise ValueError(
                "mandatory solution-MD solvated-ellipsoid construction failed"
            ) from exc
    if packing is None:
        packing = {
            "schema": "matrix.keymaker.vdw_envelope_packing.v1",
            "lattice_spacing_angstrom": 1.5,
            "envelope_clearance_angstrom": 0.25,
            "vdw_radii": "UFF",
        }
    coordinates = (
        None
        if kind == "none"
        else np.vstack(assembled_body_geometries(molecules, packing=packing))
    )
    resolved = build_boundary_request(
        boundary_request,
        coordinates,
        sampler,
        geometry_source="KEYMAKER_VDW_ENVELOPE_PACKING_V1",
        packing=packing,
    )
    validate_solution_md_boundary(resolved, molecules, sampler)
    return resolved


def solution_md_requires_fixed_solute(
    boundary: Mapping[str, Any],
    molecules: Sequence[Mapping[str, Any]],
    sampler: str,
) -> bool:
    """Return whether a request is a solution MD rather than pure solvent/isolated MD."""

    if str(sampler).strip().upper() != "MOLECULAR_DYNAMICS":
        return False
    records = tuple(molecules)
    roles = tuple(str(item.get("role", "auto")).strip().lower() for item in records)
    explicit_solute = roles.count("solute")
    explicit_solvent = roles.count("solvent")
    if explicit_solute or explicit_solvent:
        if explicit_solute == 0 and explicit_solvent == 1 and len(records) == 1:
            return False
        if explicit_solute != 1 or explicit_solvent != 1 or len(records) != 2:
            raise ValueError(
                "solution MD currently requires exactly one solute species and one "
                "solvent species; pure solvent must contain only the solvent species"
            )
        return True
    kind = str(boundary.get("kind", "none")).strip().lower()
    return kind != "none" and len(records) > 1


def validate_solution_md_boundary(
    boundary: Mapping[str, Any],
    molecules: Sequence[Mapping[str, Any]],
    sampler: str,
) -> None:
    """Fail closed if a solution MD bypasses the immutable construction protocol."""

    if not solution_md_requires_fixed_solute(boundary, molecules, sampler):
        return
    packing = boundary.get("packing")
    if not isinstance(packing, Mapping):
        raise ValueError("solution MD boundary lacks the frozen ARCHITECT packing")
    if (
        boundary.get("kind") != "ellipsoid"
        or boundary.get("auto_dimensions") is not False
        or packing.get("schema") != "matrix.keymaker.solvated_ellipsoid.v1"
        or packing.get("owner") != "ARCHITECT"
        or packing.get("solute_body_indices") != [0]
        or packing.get("solute_pose_policy")
        != "FIXED_INITIAL_CENTER_AND_PRINCIPAL_AXES"
        or not str(packing.get("sha256", ""))
    ):
        raise ValueError(
            "solution MD must use the immutable ARCHITECT spherical-bath to "
            "solvated-ellipsoid protocol with fixed solute pose"
        )


def _solute_and_solvent(
    molecules: Sequence[Mapping[str, Any]],
) -> tuple[Mapping[str, Any], Mapping[str, Any]] | None:
    records = tuple(molecules)
    explicit_solute = tuple(
        item for item in records if str(item.get("role", "")).strip().lower() == "solute"
    )
    explicit_solvent = tuple(
        item for item in records if str(item.get("role", "")).strip().lower() == "solvent"
    )
    if explicit_solute or explicit_solvent:
        if len(explicit_solute) != 1 or len(explicit_solvent) != 1:
            raise ValueError("solvated MD requires exactly one solute and one solvent species")
        if int(explicit_solute[0].get("count", 1)) != 1:
            raise ValueError("the fixed solute must have count one")
        return explicit_solute[0], explicit_solvent[0]
    singleton = tuple(item for item in records if int(item.get("count", 1)) == 1)
    repeated = tuple(item for item in records if int(item.get("count", 1)) > 1)
    if len(records) == 2 and len(singleton) == 1 and len(repeated) == 1:
        return singleton[0], repeated[0]
    return None


def variable_cell_boundary_contract(
    boundary: Mapping[str, Any],
    *,
    center_bohr: np.ndarray,
    semiaxes_bohr: np.ndarray,
    rotation: np.ndarray,
) -> dict[str, Any]:
    """Delegate a variable-cell revision to the EPOC contract owner."""

    return variable_cell_boundary_request(
        boundary,
        center_bohr=center_bohr,
        semiaxes_bohr=semiaxes_bohr,
        rotation=rotation,
    )


__all__ = [
    "ANGSTROM_TO_BOHR",
    "BOUNDARY_SCHEMA",
    "assembled_body_geometries",
    "assembled_molecular_instances",
    "boundary_signature",
    "resolve_boundary_contract",
    "solution_md_requires_fixed_solute",
    "validate_solution_md_boundary",
    "variable_cell_boundary_contract",
]
