"""Deterministic in-process LINK/ZAFF engine for the KEYMAKER scientific corpus."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from matrix_architect import build_zaff_seed_force_field, evaluate_force_field
from matrix_chem import rotation_matrix_from_vector
from matrix_mifune import AnalyticEvaluation
from matrix_epoc import (
    ellipsoidal_molecular_constraint_violation,
    ellipsoidal_repulsive_site_boundary,
)

from .simulation_boundary import (
    ANGSTROM_TO_BOHR,
    assembled_molecular_instances,
    boundary_signature,
)


class KeymakerValidationZaffEngine:
    """Use MATRIX's transferable ZAFF seed and analytic repulsive wall."""

    configure_for_isolated = True

    def __init__(self, settings: Mapping[str, Any]) -> None:
        self.settings = dict(settings)
        self.request: dict[str, Any] | None = None
        self.boundary: dict[str, Any] | None = None
        self.elements: tuple[str, ...] = ()
        self.reference = np.empty((0, 3))
        self.body_slices: tuple[slice, ...] = ()
        self.force_field: Any = None
        self.wall: Any = None

    def configure_keymaker_simulation(
        self,
        *,
        request: Mapping[str, Any],
        boundary: Mapping[str, Any],
    ) -> dict[str, Any]:
        self.request = dict(request)
        self.boundary = dict(boundary)
        molecules = [
            item
            for item in request.get("molecules", [])
            if isinstance(item, Mapping)
        ]
        instances = assembled_molecular_instances(molecules)
        elements: list[str] = []
        coordinates: list[np.ndarray] = []
        slices = []
        offset = 0
        for atoms, geometry in instances:
            elements.extend(atoms)
            coordinates.append(np.asarray(geometry, dtype=float))
            slices.append(slice(offset, offset + len(atoms)))
            offset += len(atoms)
        self.elements = tuple(elements)
        self.reference = np.vstack(coordinates)
        self.body_slices = tuple(slices)
        reference_field = self.settings.get("reference_field")
        if reference_field is not None:
            import json
            from pathlib import Path
            from matrix_architect.model import ZaffForceField
            self.force_field = ZaffForceField.from_dict(json.loads(Path(reference_field).read_text()))
            if (self.force_field.atoms != self.elements or not np.array_equal(
                    self.force_field.reference_coordinates_angstrom, self.reference)):
                raise ValueError("validation replay requires the exact archived field geometry")
        else:
            self.force_field = build_zaff_seed_force_field(
                self.elements,
                self.reference,
                None,
                charge_source="KEYMAKER validation transferable ZAFF seed",
                bond_order_source="KEYMAKER validation topology",
            )
        self.wall = None
        if boundary.get("kind") != "none":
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
                layer_depth_bohr=float(
                    wall.get("layer_depth_angstrom", 1.5)
                )
                * ANGSTROM_TO_BOHR,
            )
        owner = (
            "MIFUNE"
            if request.get("sampler") == "MOLECULAR_DYNAMICS"
            else "SENTINEL"
        )
        return {
            "schema": "matrix.keymaker.engine_boundary_acknowledgement.v1",
            "owner": owner,
            "boundary_signature": boundary_signature(boundary),
            "mean_field_potential_factory": dict(
                boundary.get("mean_field_potential", {})
            ).get("factory", ""),
            "strictly_repulsive": True,
            "analytic_gradient": True,
            "scientific_runtime": "ARCHITECT transferable seed + ZAFF E/G",
        }

    def evaluate_batch(
        self,
        points: np.ndarray,
        *,
        request: Mapping[str, Any],
        active_variables: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        del request, active_variables
        return [self._evaluate_point(point) for point in np.asarray(points)]

    def _evaluate_point(self, point: np.ndarray) -> dict[str, Any]:
        coordinates = self.reference.copy()
        values = np.asarray(point, dtype=float)
        for body_index, body_slice in enumerate(self.body_slices[1:], start=1):
            start = 6 * (body_index - 1)
            translation = values[start : start + 3]
            rotation_vector = values[start + 3 : start + 6]
            body = coordinates[body_slice]
            center = np.mean(body, axis=0)
            rotation = rotation_matrix_from_vector(rotation_vector)
            coordinates[body_slice] = (
                (body - center) @ rotation.T + center + translation
            )
        result = self._energy_gradient(coordinates)
        violation = self._violation(coordinates)
        return {
            "energy_hartree": result.energy_hartree,
            "coordinates_angstrom": coordinates,
            "elements": self.elements,
            "constraint_violation": violation,
            "engine": "MATRIX ARCHITECT/ZAFF transferable seed",
        }

    def energy_gradient(self, coordinates_bohr: np.ndarray) -> AnalyticEvaluation:
        return self._energy_gradient(
            np.asarray(coordinates_bohr, dtype=float) / ANGSTROM_TO_BOHR
        )

    def _energy_gradient(self, coordinates_angstrom: np.ndarray) -> AnalyticEvaluation:
        if self.force_field is None:
            raise RuntimeError("validation ZAFF engine is not configured")
        evaluated = evaluate_force_field(
            self.force_field,
            coordinates_angstrom,
            properties=("energy", "gradient"),
        )
        energy = float(evaluated.energy_hartree)
        gradient = np.asarray(
            evaluated.gradient_hartree_per_bohr, dtype=float
        ).reshape(-1, 3)
        if self.wall is not None:
            wall = self.wall.evaluate(
                coordinates_angstrom * ANGSTROM_TO_BOHR,
                self.elements,
            )
            energy += float(wall.energy_hartree)
            gradient += np.asarray(
                wall.gradient_hartree_per_bohr, dtype=float
            ).reshape(-1, 3)
        return AnalyticEvaluation(energy, gradient)

    def _violation(self, coordinates_angstrom: np.ndarray) -> float:
        assert self.boundary is not None
        if self.boundary.get("kind") == "none":
            return 0.0
        return ellipsoidal_molecular_constraint_violation(
            coordinates_angstrom * ANGSTROM_TO_BOHR,
            np.asarray(self.boundary["center_bohr"], dtype=float),
            np.asarray(self.boundary["semiaxes_bohr"], dtype=float),
            np.asarray(self.boundary["rotation"], dtype=float),
            safety_fraction=float(
                dict(self.boundary.get("wall", {})).get(
                    "constraint_safety_fraction", 5.0e-4
                )
            ),
        )


def build_engine(settings: Mapping[str, Any]) -> KeymakerValidationZaffEngine:
    return KeymakerValidationZaffEngine(settings)


__all__ = ["KeymakerValidationZaffEngine", "build_engine"]
