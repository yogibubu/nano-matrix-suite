"""Built-in KEYMAKER bridge from rigid SENTINEL poses to LINK backends."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
from matrix_chem import (
    build_topology_objects,
    continuous_hydrogen_bond_coordination,
    preprocess_to_enriched_xyz,
    prepare_hydrogen_bond_recognition,
    rotation_matrix_from_vector,
    topology_bonds_from_xyzin,
    write_xyz,
)
from matrix_link import QMScanBackend, ScanPoint, run_qm_scan_points
from matrix_sentinel import hydrogen_bond_interaction_score
from matrix_link import geometry_filter_rejection

from .simulation_boundary import (
    ANGSTROM_TO_BOHR,
    assembled_molecular_instances,
    boundary_signature,
)


class KeymakerLinkEngine:
    """Realize fixed molecular bodies and evaluate them through native LINK."""

    configure_for_isolated = True

    def __init__(self, settings: Mapping[str, Any]) -> None:
        self.settings = dict(settings)
        self.elements: tuple[str, ...] = ()
        self.reference = np.empty((0, 3), dtype=float)
        self.body_slices: tuple[slice, ...] = ()
        self.reference_center = np.zeros(3, dtype=float)
        self.boundary: dict[str, Any] = {}
        self.wall: Any = None
        self._temporary = tempfile.TemporaryDirectory(prefix="matrix-keymaker-link-")
        self._root = Path(self._temporary.name)
        self._xyzin = self._root / "system.xyzin"
        self._batch = 0
        self.backend: QMScanBackend | None = None
        self._filter_service: Any = None
        self._hbond_plan: Any = None
        self._aromatic_hbond_donors: tuple[tuple[int, int], ...] = ()
        self._aromatic_acceptor_rings: tuple[tuple[int, ...], ...] = ()
        self._hbond_intermolecular_only = True
        self._translation_coordinates = "spherical-shell"
        self._maximum_rotation_radian = np.deg2rad(118.0)

    def configure_keymaker_simulation(
        self,
        *,
        request: Mapping[str, Any],
        boundary: Mapping[str, Any],
    ) -> dict[str, Any]:
        molecules = [
            item for item in request.get("molecules", []) if isinstance(item, Mapping)
        ]
        instances = assembled_molecular_instances(molecules)
        elements: list[str] = []
        coordinates: list[np.ndarray] = []
        slices: list[slice] = []
        offset = 0
        for atoms, geometry in instances:
            elements.extend(atoms)
            coordinates.append(np.asarray(geometry, dtype=float))
            slices.append(slice(offset, offset + len(atoms)))
            offset += len(atoms)
        self.elements = tuple(elements)
        self.reference = np.vstack(coordinates)
        self.body_slices = tuple(slices)
        self.reference_center = np.mean(
            self.reference[self.body_slices[0]], axis=0
        )
        self.boundary = dict(boundary)
        analysis = dict(request.get("analysis", {}))
        hbond_scope = str(analysis.get("hbond_scope", "intermolecular")).strip().lower()
        if hbond_scope not in {"intermolecular", "all_pairs"}:
            raise ValueError("hbond_scope must be intermolecular or all_pairs")
        self._hbond_intermolecular_only = hbond_scope == "intermolecular"
        pose_policy = dict(
            dict(request.get("search", {})).get("pose_policy", {})
        )
        self._translation_coordinates = str(
            pose_policy.get("translation_coordinates", "spherical-shell")
        )
        self._maximum_rotation_radian = np.deg2rad(
            float(pose_policy.get("maximum_rotation_degrees", 118.0))
        )

        source_xyz = self._root / "system.xyz"
        write_xyz(source_xyz, self.elements, self.reference, comment="KEYMAKER rigid bodies")
        preprocess_to_enriched_xyz(source_xyz, self._xyzin)
        self._filter_service = SimpleNamespace(
            atoms=self.elements,
            reference_coordinates=self.reference,
            xyzin_path=self._xyzin,
        )
        from matrix_chem.topology.elements import atomic_number

        atomic_numbers = tuple(
            int(atomic_number(symbol) or 0) for symbol in self.elements
        )
        bonded_pairs = tuple(
            (left - 1, right - 1)
            for left, right in topology_bonds_from_xyzin(self._xyzin)
        )
        adjacency = [set() for _ in atomic_numbers]
        for left, right in bonded_pairs:
            adjacency[left].add(right)
            adjacency[right].add(left)
        acceptors = tuple(
            index
            for index, number in enumerate(atomic_numbers)
            if number in {8, 15, 16}
            or (
                number == 7
                and not any(atomic_numbers[neighbor] == 1 for neighbor in adjacency[index])
            )
        )
        self._hbond_plan = prepare_hydrogen_bond_recognition(
            atomic_numbers,
            bonded_pairs,
            acceptor_atoms=acceptors,
        )
        self._aromatic_hbond_donors = tuple(
            (neighbor, index)
            for index, number in enumerate(atomic_numbers)
            if number == 1
            for neighbor in adjacency[index]
            if atomic_numbers[neighbor] in {7, 8, 16}
        )
        aromatic_rings: list[tuple[int, ...]] = []
        for body_slice in self.body_slices:
            start = int(body_slice.start or 0)
            stop = int(body_slice.stop or len(self.reference))
            _continuous, _graph, rings, _synthons, aromaticity = (
                build_topology_objects(
                    self.reference[body_slice],
                    atomic_numbers[start:stop],
                )
            )
            aromatic_rings.extend(
                tuple(start + int(atom) for atom in ring.atoms)
                for ring in rings
                if int(ring.index) in aromaticity.aromatic_rings
            )
        self._aromatic_acceptor_rings = tuple(aromatic_rings)

        evaluation = dict(request.get("evaluation", {}))
        level = str(
            evaluation.get("level")
            or dict(request.get("parameters", {})).get("energy_level", "GFN-FF")
        ).strip()
        if level not in {"GFN-FF", "GFN2-xTB"}:
            raise ValueError(f"the built-in LINK engine does not implement {level}")
        total_charge = sum(
            int(item.get("count", 1)) * int(item.get("charge", 0))
            for item in molecules
        )
        if level == "GFN2-xTB":
            self.backend = QMScanBackend(
                name="matrix_gfn2",
                method="MATRIX-GFN2",
                charge=total_charge,
                multiplicity=1,
                processors=int(self.settings.get("threads_per_point", 1)),
                properties=("energy",),
            )
        else:
            executable = shutil.which("xtb")
            if executable is None:
                raise RuntimeError("xTB is required for the selected KEYMAKER energy level")
            self.backend = QMScanBackend(
                name="xtb",
                route="--gfnff",
                charge=total_charge,
                multiplicity=1,
                executable=executable,
                timeout=float(self.settings.get("timeout", 300.0)),
                env={
                    "OMP_NUM_THREADS": str(int(self.settings.get("threads_per_point", 1))),
                    "MKL_NUM_THREADS": str(int(self.settings.get("threads_per_point", 1))),
                },
                properties=("energy",),
            )

        self.wall = None
        if boundary.get("kind") != "none":
            from matrix_epoc import ellipsoidal_repulsive_site_boundary

            wall = dict(boundary.get("wall", {}))
            self.wall = ellipsoidal_repulsive_site_boundary(
                np.asarray(boundary["center_bohr"], dtype=float),
                np.asarray(boundary["semiaxes_bohr"], dtype=float),
                np.asarray(boundary["rotation"], dtype=float),
                self.elements,
                wall_height_hartree=float(
                    wall.get("wall_height_kcal_per_mol", 25.0)
                )
                / 627.5094740631,
                decay_per_bohr=float(wall.get("decay_per_angstrom", 3.0))
                / ANGSTROM_TO_BOHR,
                layer_depth_bohr=float(wall.get("layer_depth_angstrom", 1.5))
                * ANGSTROM_TO_BOHR,
            )
        return {
            "schema": "matrix.keymaker.engine_boundary_acknowledgement.v1",
            "owner": "SENTINEL",
            "boundary_signature": boundary_signature(boundary),
            "mean_field_potential_factory": dict(
                boundary.get("mean_field_potential", {})
            ).get("factory", ""),
            "strictly_repulsive": True,
            "analytic_gradient": True,
            "scientific_runtime": f"SENTINEL rigid poses + LINK/xTB {level}",
        }

    def evaluate_batch(
        self,
        points: np.ndarray,
        *,
        request: Mapping[str, Any],
        active_variables: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        del active_variables
        if self.backend is None or self._filter_service is None:
            raise RuntimeError("KEYMAKER LINK engine is not configured")
        geometries = [self._realize(point) for point in np.asarray(points, dtype=float)]
        config = dict(request.get("geometry_filter", {})) or {
            "preserve_connectivity": True,
            "minimum_bond_ratio": 0.65,
            "maximum_bond_ratio": 1.45,
            "minimum_nonbonded_covalent_scale": 0.65,
            "penalty_energy_hartree": 1.0e3,
        }
        accepted: list[ScanPoint] = []
        accepted_indices: list[int] = []
        records: list[dict[str, Any] | None] = [None] * len(geometries)
        for index, coordinates in enumerate(geometries):
            rejection = geometry_filter_rejection(
                self._filter_service, coordinates, config
            )
            if rejection is not None:
                records[index] = {
                    "energy_hartree": float(config["penalty_energy_hartree"]),
                    "coordinates_angstrom": coordinates,
                    "elements": self.elements,
                    "constraint_violation": 1.0,
                    "features": {
                        "continuous-hydrogen-bond-coordination": 0.0,
                        "continuous-aromatic-hydrogen-bond-coordination": 0.0,
                    },
                    "engine": "LINK geometry prefilter",
                    "geometry_filter_rejection": rejection,
                }
            else:
                accepted_indices.append(index)
                accepted.append(ScanPoint(index, 0.0, coordinates))
        if accepted:
            batch_dir = self._root / f"batch-{self._batch:06d}"
            self._batch += 1
            evaluated = run_qm_scan_points(
                self._xyzin,
                accepted,
                self.backend,
                run_dir=batch_dir,
            )
            for index, coordinates, result in zip(
                accepted_indices,
                (geometries[value] for value in accepted_indices),
                evaluated,
                strict=True,
            ):
                if result.status != "completed" or result.energy_hartree is None:
                    records[index] = {
                        "energy_hartree": float(
                            config["penalty_energy_hartree"]
                        ),
                        "coordinates_angstrom": coordinates,
                        "elements": self.elements,
                        "constraint_violation": 1.0,
                        "features": {
                            "continuous-hydrogen-bond-coordination": 0.0,
                            "continuous-aromatic-hydrogen-bond-coordination": 0.0,
                        },
                        "engine": result.source or "LINK/xTB",
                        "backend_failure": {
                            "status": result.status,
                            "message": result.message,
                            "point_index": int(index),
                        },
                    }
                    continue
                energy = float(result.energy_hartree)
                if self.wall is not None:
                    energy += float(
                        self.wall.evaluate(
                            coordinates * ANGSTROM_TO_BOHR, self.elements
                        ).energy_hartree
                    )
                records[index] = {
                    "energy_hartree": energy,
                    "coordinates_angstrom": coordinates,
                    "elements": self.elements,
                    "constraint_violation": 0.0,
                    "features": {
                        "continuous-hydrogen-bond-coordination": (
                            continuous_hydrogen_bond_coordination(
                                self._hbond_plan,
                                coordinates,
                                intermolecular_only=self._hbond_intermolecular_only,
                            )
                        ),
                        "continuous-aromatic-hydrogen-bond-coordination": (
                            _aromatic_hydrogen_bond_coordination(
                                coordinates,
                                donor_hydrogens=self._aromatic_hbond_donors,
                                aromatic_rings=self._aromatic_acceptor_rings,
                                body_slices=self.body_slices,
                            )
                        ),
                    },
                    "engine": result.source,
                }
        return [dict(record) for record in records if record is not None]

    def _realize(self, point: np.ndarray) -> np.ndarray:
        coordinates = self.reference.copy()
        values = np.asarray(point, dtype=float)
        for body_index, body_slice in enumerate(self.body_slices[1:], start=1):
            start = 6 * (body_index - 1)
            body = coordinates[body_slice]
            center = np.mean(body, axis=0)
            raw_rotation = values[start + 3 : start + 6]
            rotation_norm = float(np.linalg.norm(raw_rotation))
            rotation_vector = (
                raw_rotation
                if rotation_norm <= 1.0e-15
                else raw_rotation
                * (
                    self._maximum_rotation_radian
                    * np.tanh(
                        rotation_norm / self._maximum_rotation_radian
                    )
                    / rotation_norm
                )
            )
            rotation = rotation_matrix_from_vector(rotation_vector)
            if self._translation_coordinates == "spherical-shell":
                radius = float(values[start])
                cosine = float(np.clip(values[start + 1], -1.0, 1.0))
                azimuth = float(values[start + 2])
                sine = float(np.sqrt(max(0.0, 1.0 - cosine * cosine)))
                translation = radius * np.asarray(
                    (
                        sine * np.cos(azimuth),
                        sine * np.sin(azimuth),
                        cosine,
                    )
                )
            elif self._translation_coordinates == "cartesian":
                translation = values[start : start + 3]
            else:
                raise ValueError(
                    "unsupported intermolecular translation-coordinate contract"
                )
            coordinates[body_slice] = (
                (body - center) @ rotation.T
                + self.reference_center
                + translation
            )
        return coordinates


def _aromatic_hydrogen_bond_coordination(
    coordinates: np.ndarray,
    *,
    donor_hydrogens: Sequence[tuple[int, int]],
    aromatic_rings: Sequence[tuple[int, ...]],
    body_slices: Sequence[slice],
) -> float:
    """Sum the best smooth intermolecular X-H...ring-centre score per H."""

    atom_body = np.empty(len(coordinates), dtype=int)
    for body_index, body_slice in enumerate(body_slices):
        atom_body[body_slice] = body_index
    defaults = {
        "distance_cutoff_angstrom": 2.5,
        "distance_width_angstrom": 0.2,
        "angle_center_degrees": 180.0,
        "angle_width_degrees": 25.0,
        "ring_normal_width_degrees": 30.0,
        "pi_normal_width_degrees": 30.0,
    }
    total = 0.0
    for donor, hydrogen in donor_hydrogens:
        eligible = (
            ring
            for ring in aromatic_rings
            if atom_body[ring[0]] != atom_body[donor]
        )
        scores = [
            hydrogen_bond_interaction_score(
                {
                    "donor": donor,
                    "hydrogen": hydrogen,
                    "acceptor_ring": list(ring),
                },
                coordinates=np.asarray(coordinates, dtype=float),
                index_base=0,
                defaults=defaults,
            )
            for ring in eligible
        ]
        if scores:
            total += max(scores)
    return float(total)


def build_engine(settings: Mapping[str, Any]) -> KeymakerLinkEngine:
    return KeymakerLinkEngine(settings)


__all__ = ["KeymakerLinkEngine", "build_engine"]
