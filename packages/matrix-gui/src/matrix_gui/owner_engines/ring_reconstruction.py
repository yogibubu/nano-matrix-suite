"""Keymaker orchestration for complete ring reconstruction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
import tomllib
from typing import Sequence

import numpy as np

from matrix_chem import build_topology_objects, read_geometry, write_xyz
from matrix_chem.topology.elements import atomic_number
from matrix_smith import (
    detach_ring_substituents,
    detach_ring_system_substituents,
    reconstruct_ring_from_cp,
    reconstruct_ring_system_from_cp,
    reposition_ring_substituents,
    substituent_rigidity_error,
)
from ..atomic_io import atomic_json_write


RING_RECONSTRUCTION_SCHEMA = "matrix.keymaker.ring_reconstruction.v1"


def _json_safe(value):
    """Return provenance metadata with JSON-compatible keys and values."""
    if isinstance(value, dict):
        converted = {}
        for key, item in value.items():
            if isinstance(key, tuple):
                json_key = "(" + ",".join(str(part) for part in key) + ")"
            else:
                json_key = str(key)
            converted[json_key] = _json_safe(item)
        return converted
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


@dataclass(frozen=True)
class RingReconstructionSettings:
    source: Path
    target_cp_components: tuple[float, ...]
    output_dir: Path
    ring_index: int = 0
    angle_weights: tuple[float, ...] = ()


@dataclass(frozen=True)
class RingReconstructionState:
    output_geometry: Path
    manifest: Path
    ring_atoms: tuple[int, ...]
    ring_system_atoms: tuple[int, ...]
    ring_system_ring_count: int
    reconstruction_mode: str
    evaluations: int
    substituent_components: tuple[tuple[int, ...], ...]
    cp_residual_norm_angstrom: float
    maximum_ring_bond_error_angstrom: float
    maximum_molecular_bond_error_angstrom: float
    angle_rms_degrees: float
    angle_max_degrees: float
    substituent_rigidity_error_angstrom: float
    tetrahedral_centers_audited: tuple[int, ...]
    stereochemistry_preserved: bool
    topology_preserved: bool
    accepted: bool
    schema: str = RING_RECONSTRUCTION_SCHEMA


class RingReconstructionWorkflow:
    """Run ORACLE → SMITH reconstruction → reattachment → ORACLE validation."""

    def run(self, settings: RingReconstructionSettings) -> RingReconstructionState:
        source = Path(settings.source).expanduser().resolve()
        output_dir = Path(settings.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        geometry = read_geometry(source)
        numbers = tuple(int(atomic_number(atom) or 0) for atom in geometry.atoms)
        if any(number <= 0 for number in numbers):
            raise ValueError("Keymaker could not assign an atomic number to every atom")

        _continuous, graph, ringset, _synthons, _aromaticity = build_topology_objects(
            geometry.coordinates_angstrom,
            numbers,
        )
        rings = tuple(tuple(int(atom) for atom in ring.atoms) for ring in ringset.rings)
        if not rings:
            raise ValueError("ORACLE found no molecular ring")
        if settings.ring_index < 0 or settings.ring_index >= len(rings):
            raise IndexError(f"ring index must be between 1 and {len(rings)}")
        ring = rings[settings.ring_index]
        connected_indices = _connected_ring_indices(ringset, settings.ring_index)
        system_rings = tuple(rings[index] for index in connected_indices)
        protected = tuple(sorted({atom for item in system_rings for atom in item}))
        coupled = any(
            len(set(system_rings[left]) & set(system_rings[right])) >= 2
            for left in range(len(system_rings))
            for right in range(left + 1, len(system_rings))
        )
        if coupled:
            selected_system_index = connected_indices.index(settings.ring_index)
            plan = detach_ring_system_substituents(
                geometry.coordinates_angstrom,
                graph.bonds,
                system_rings,
                selected_ring_index=selected_system_index,
            )
        else:
            plan = detach_ring_substituents(
                geometry.coordinates_angstrom,
                graph.bonds,
                ring,
                protected_atoms=protected,
            )

        angle_weights: Sequence[float] | None = settings.angle_weights or None
        reference_ring = geometry.coordinates_angstrom[np.asarray(ring, dtype=int)]
        if coupled:
            reconstruction = reconstruct_ring_system_from_cp(
                geometry.coordinates_angstrom,
                ring,
                protected,
                graph.bonds,
                settings.target_cp_components,
                angle_weights=angle_weights,
            )
            updated = reconstruction.coordinates.copy()
            reconstruction_mode = "coupled-ring-system"
        else:
            reconstruction = reconstruct_ring_from_cp(
                reference_ring,
                settings.target_cp_components,
                angle_weights=angle_weights,
            )
            updated = geometry.coordinates_angstrom.copy()
            updated[np.asarray(ring, dtype=int)] = reconstruction.coordinates
            reconstruction_mode = "single-ring-with-rigid-components"
        complete = reposition_ring_substituents(plan, updated)
        rigidity_error = substituent_rigidity_error(plan, complete)
        stereochemical_audit = audit_tetrahedral_orientation(
            geometry.coordinates_angstrom,
            complete,
            graph.bonds,
        )
        molecular_bond_error = max(
            abs(
                float(np.linalg.norm(complete[left] - complete[right]))
                - float(
                    np.linalg.norm(
                        geometry.coordinates_angstrom[left]
                        - geometry.coordinates_angstrom[right]
                    )
                )
            )
            for left, right in graph.bonds
        )

        topology_preserved = False
        topology_error = ""
        try:
            _cg2, graph2, _rings2, _synthons2, _aromaticity2 = build_topology_objects(
                complete,
                numbers,
            )
            original_bonds = {tuple(sorted(pair)) for pair in graph.bonds}
            final_bonds = {tuple(sorted(pair)) for pair in graph2.bonds}
            topology_preserved = original_bonds == final_bonds
            if not topology_preserved:
                topology_error = (
                    f"bond graph changed: lost={sorted(original_bonds - final_bonds)}, "
                    f"gained={sorted(final_bonds - original_bonds)}"
                )
        except ValueError as exc:
            topology_error = str(exc)

        accepted = bool(
            reconstruction.converged
            and rigidity_error <= 1.0e-8
            and molecular_bond_error <= 2.0e-8
            and stereochemical_audit["preserved"]
            and topology_preserved
        )
        output_geometry = write_xyz(
            output_dir / "ring-reconstructed.xyz",
            geometry.atoms,
            complete,
            comment=(
                "Keymaker ring reconstruction; substituents detached and reattached; "
                f"accepted={str(accepted).lower()}"
            ),
        )
        manifest = output_dir / "ring-reconstruction.json"
        payload = {
            "schema": RING_RECONSTRUCTION_SCHEMA,
            "source": _portable_path(source),
            "source_sha256": _sha256(source),
            "output_geometry": _portable_path(output_geometry),
            "output_geometry_sha256": _sha256(output_geometry),
            "input_geometry_provenance": {
                "source_format": geometry.source_format,
                "atom_count": len(geometry.atoms),
                "metadata": _json_safe(geometry.metadata),
            },
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": _distribution_version("scipy"),
                "matrix-switch": _project_version("matrix-switch"),
                "matrix-chem": _project_version("matrix-chem"),
                "matrix-gui": _project_version("matrix-gui"),
                "matrix-smith": _project_version("matrix-smith"),
            },
            "ring_index_one_based": settings.ring_index + 1,
            "ring_atoms_one_based": [atom + 1 for atom in ring],
            "ring_system_ring_indices_one_based": [index + 1 for index in connected_indices],
            "protected_ring_atoms_one_based": [atom + 1 for atom in protected],
            "reconstruction_mode": reconstruction_mode,
            "target_cp_components_angstrom": list(settings.target_cp_components),
            "angle_weights": list(settings.angle_weights),
            "substituents": [
                {
                    "anchor_one_based": component.anchor + 1,
                    "atoms_one_based": [atom + 1 for atom in component.atoms],
                }
                for component in plan.components
            ],
            "reconstruction": asdict(reconstruction) | {"coordinates": None},
            "substituent_rigidity_error_angstrom": rigidity_error,
            "tetrahedral_orientation_audit": stereochemical_audit,
            "maximum_molecular_bond_error_angstrom": molecular_bond_error,
            "topology_preserved": topology_preserved,
            "topology_error": topology_error,
            "accepted": accepted,
            "orchestration": [
                "ORACLE topology, ring-system labelling and attachment multiplicity",
                "SMITH attachment classification and mono-anchor component detachment",
                f"SMITH constrained CP-to-Cartesian {reconstruction_mode}",
                "SMITH proper-rotation reattachment in local ring frames",
                "Keymaker tetrahedral-orientation validation",
                "ORACLE complete molecular-graph validation",
            ],
        }
        atomic_json_write(manifest, payload)
        return RingReconstructionState(
            output_geometry=output_geometry,
            manifest=manifest,
            ring_atoms=ring,
            ring_system_atoms=protected,
            ring_system_ring_count=len(system_rings),
            reconstruction_mode=reconstruction_mode,
            evaluations=reconstruction.evaluations,
            substituent_components=tuple(component.atoms for component in plan.components),
            cp_residual_norm_angstrom=reconstruction.cp_residual_norm_angstrom,
            maximum_ring_bond_error_angstrom=reconstruction.maximum_bond_error_angstrom,
            maximum_molecular_bond_error_angstrom=molecular_bond_error,
            angle_rms_degrees=reconstruction.angle_rms_degrees,
            angle_max_degrees=reconstruction.angle_max_degrees,
            substituent_rigidity_error_angstrom=rigidity_error,
            tetrahedral_centers_audited=tuple(
                int(center) for center in stereochemical_audit["centers_zero_based"]
            ),
            stereochemistry_preserved=bool(stereochemical_audit["preserved"]),
            topology_preserved=topology_preserved,
            accepted=accepted,
        )


def _connected_ring_indices(ringset, selected: int) -> tuple[int, ...]:
    pending = [int(selected)]
    connected: set[int] = set()
    while pending:
        index = pending.pop()
        if index in connected:
            continue
        connected.add(index)
        pending.extend(int(item) for item in ringset.rings[index].connected_rings)
    return tuple(sorted(connected))


def audit_tetrahedral_orientation(
    reference_coordinates: np.ndarray,
    product_coordinates: np.ndarray,
    bonds: Sequence[tuple[int, int]],
    *,
    volume_tolerance_angstrom3: float = 1.0e-6,
) -> dict[str, object]:
    """Audit orientation at every nonplanar four-coordinate atom.

    The ordered neighbor tetrahedron supplies a label-stable signed volume.
    Its sign is invariant under translation and proper rotation and can change
    only by crossing a degenerate geometry.  Auditing all nonplanar
    four-coordinate atoms is intentionally stricter than relying on optional
    input-format stereochemical annotations.
    """

    reference = np.asarray(reference_coordinates, dtype=float)
    product = np.asarray(product_coordinates, dtype=float)
    if reference.shape != product.shape or reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError("reference and product coordinates must have matching (N, 3) shape")
    if volume_tolerance_angstrom3 <= 0.0:
        raise ValueError("volume_tolerance_angstrom3 must be positive")
    adjacency = [set() for _ in reference]
    for left, right in bonds:
        left, right = int(left), int(right)
        if left == right or min(left, right) < 0 or max(left, right) >= len(reference):
            raise ValueError("invalid molecular bond")
        adjacency[left].add(right)
        adjacency[right].add(left)

    centers: list[int] = []
    initial: list[float] = []
    final: list[float] = []
    for center, neighbors_set in enumerate(adjacency):
        if len(neighbors_set) != 4:
            continue
        neighbors = np.asarray(sorted(neighbors_set), dtype=int)
        reference_vertices = reference[neighbors]
        product_vertices = product[neighbors]
        reference_volume = _oriented_tetrahedral_volume(reference_vertices)
        if abs(reference_volume) <= volume_tolerance_angstrom3:
            continue
        centers.append(center)
        initial.append(reference_volume)
        final.append(_oriented_tetrahedral_volume(product_vertices))
    preserved = all(
        abs(product_volume) > volume_tolerance_angstrom3
        and reference_volume * product_volume > 0.0
        for reference_volume, product_volume in zip(initial, final, strict=True)
    )
    return {
        "centers_zero_based": centers,
        "centers_one_based": [center + 1 for center in centers],
        "reference_volumes_angstrom3": initial,
        "product_volumes_angstrom3": final,
        "volume_tolerance_angstrom3": volume_tolerance_angstrom3,
        "preserved": bool(preserved),
    }


def _oriented_tetrahedral_volume(vertices: np.ndarray) -> float:
    return float(
        np.linalg.det(
            np.column_stack(
                (
                    vertices[0] - vertices[3],
                    vertices[1] - vertices[3],
                    vertices[2] - vertices[3],
                )
            )
        )
    )


def _portable_path(path: Path) -> str:
    resolved = Path(path).resolve()
    for base in (_repository_root(), Path.cwd().resolve()):
        try:
            return str(resolved.relative_to(base))
        except ValueError:
            continue
    return str(resolved)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _distribution_version(distribution: str) -> str | None:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def _project_version(project: str) -> str | None:
    """Prefer the checked-out project version to an older installed wheel."""

    repository = _repository_root()
    pyproject = repository / "packages" / project / "pyproject.toml"
    if pyproject.is_file():
        payload = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        return str(payload["project"]["version"])
    return _distribution_version(project)


def _repository_root() -> Path:
    candidate = Path(__file__).resolve().parents[4]
    if (candidate / "packages").is_dir():
        return candidate
    return Path.cwd().resolve()
