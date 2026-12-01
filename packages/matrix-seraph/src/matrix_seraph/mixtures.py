"""Multicomponent finite-domain construction built from SERAPH owner services."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from .builder import SeraphBuild, SeraphBuilder, SeraphRequest, SolventTemplate


SERAPH_MIXTURE_REQUEST_SCHEMA = "matrix.seraph.mixture_request.v1"
SERAPH_MIXTURE_BUILD_SCHEMA = "matrix.seraph.mixture_build.v1"
SERAPH_MIXED_POSE_SCHEMA = "matrix.seraph.mixed_rigid_pose.v1"


@dataclass(frozen=True)
class SeraphComponent:
    template: SolventTemplate
    count: int
    role: str = "solvent"

    def __post_init__(self) -> None:
        role = str(self.role).strip().lower()
        if int(self.count) < 1:
            raise ValueError("each SERAPH mixture component needs a positive count")
        if role not in {"solvent", "cosolvent", "cation", "anion"}:
            raise ValueError("SERAPH component role is invalid")
        if role == "cation" and self.template.charge <= 0:
            raise ValueError("a cation component must have positive charge")
        if role == "anion" and self.template.charge >= 0:
            raise ValueError("an anion component must have negative charge")
        object.__setattr__(self, "count", int(self.count))
        object.__setattr__(self, "role", role)


@dataclass(frozen=True)
class SeraphMixtureRequest:
    solute_elements: tuple[str, ...]
    solute_coordinates_angstrom: np.ndarray
    solute_charges_e: np.ndarray
    components: tuple[SeraphComponent, ...]
    expected_total_charge: int | None = None
    dielectric: float = 78.3553
    vacuum_search: bool = False
    quality: str = "quick"
    candidates_per_step: int = 32
    wall_factor: float = 1.5
    seed: int = 61453
    compute_backend: str = "auto"
    workers: int = 0
    schema: str = SERAPH_MIXTURE_REQUEST_SCHEMA

    def __post_init__(self) -> None:
        elements = tuple(str(value) for value in self.solute_elements)
        coordinates = np.asarray(self.solute_coordinates_angstrom, dtype=float)
        charges = np.asarray(self.solute_charges_e, dtype=float)
        components = tuple(self.components)
        if (
            not elements
            or coordinates.shape != (len(elements), 3)
            or charges.shape != (len(elements),)
            or not components
            or np.any(~np.isfinite(coordinates))
            or np.any(~np.isfinite(charges))
        ):
            raise ValueError("SERAPH mixture solute or components are invalid")
        total_charge = int(round(float(np.sum(charges)))) + sum(
            component.count * component.template.charge
            for component in components
        )
        if (
            self.expected_total_charge is not None
            and total_charge != int(self.expected_total_charge)
        ):
            raise ValueError(
                "SERAPH mixture charge does not match expected_total_charge"
            )
        coordinates = coordinates.copy()
        charges = charges.copy()
        coordinates.setflags(write=False)
        charges.setflags(write=False)
        object.__setattr__(self, "solute_elements", elements)
        object.__setattr__(self, "solute_coordinates_angstrom", coordinates)
        object.__setattr__(self, "solute_charges_e", charges)
        object.__setattr__(self, "components", components)

    @property
    def total_component_count(self) -> int:
        return sum(component.count for component in self.components)

    @property
    def total_charge(self) -> int:
        return int(round(float(np.sum(self.solute_charges_e)))) + sum(
            component.count * component.template.charge
            for component in self.components
        )

    @property
    def mixed_pose_space(self) -> "MixedRigidPoseSpace":
        """Return the simultaneous independent-pose genome for this request."""

        return MixedRigidPoseSpace(self.components)


@dataclass(frozen=True)
class MixedRigidPoseSpace:
    """Independent rigid-pose genome for a heterogeneous solvent mixture.

    Components are expanded according to their requested counts.  The order
    is deterministic and each expanded fragment owns six variables
    (translation plus rotation-vector); no component is padded or merged with
    another species.
    """

    components: tuple[SeraphComponent, ...]
    schema: str = SERAPH_MIXED_POSE_SCHEMA

    def __post_init__(self) -> None:
        components = tuple(self.components)
        if not components:
            raise ValueError("a mixed rigid pose space needs components")
        object.__setattr__(self, "components", components)

    @property
    def expanded_components(self) -> tuple[SeraphComponent, ...]:
        return tuple(
            component
            for component in self.components
            for _ in range(component.count)
        )

    @property
    def active_variables(self) -> int:
        return 6 * len(self.expanded_components)

    @property
    def fragment_atom_counts(self) -> tuple[int, ...]:
        return tuple(
            len(component.template.elements)
            for component in self.expanded_components
        )

    @property
    def fragment_names(self) -> tuple[str, ...]:
        return tuple(
            component.template.name for component in self.expanded_components
        )

    def realize(self, values: object) -> tuple[np.ndarray, ...]:
        from matrix_chem.geometry_alignment import rotation_matrix_from_vector

        pose = np.asarray(values, dtype=float)
        if pose.shape != (self.active_variables,):
            raise ValueError(
                f"mixed rigid pose needs {self.active_variables} variables"
            )
        realized: list[np.ndarray] = []
        for index, component in enumerate(self.expanded_components):
            block = pose[6 * index : 6 * index + 6]
            template = np.asarray(component.template.coordinates_angstrom, dtype=float)
            centered = template - np.mean(template, axis=0)
            rotation = rotation_matrix_from_vector(block[3:6])
            realized.append(centered @ rotation.T + block[:3])
        return tuple(realized)

    def realize_flat(self, values: object) -> np.ndarray:
        return np.vstack(self.realize(values))


@dataclass(frozen=True)
class SeraphMixtureBuild:
    request: SeraphMixtureRequest
    molecule_coordinates_angstrom: tuple[np.ndarray, ...]
    molecule_component_indices: tuple[int, ...]
    component_builds: tuple[SeraphBuild, ...]
    handoff: Mapping[str, Any]
    schema: str = SERAPH_MIXTURE_BUILD_SCHEMA

    @property
    def molecule_count(self) -> int:
        return len(self.molecule_coordinates_angstrom)

    @property
    def combined_elements(self) -> tuple[str, ...]:
        result = list(self.request.solute_elements)
        for component_index in self.molecule_component_indices:
            result.extend(self.request.components[component_index].template.elements)
        return tuple(result)

    @property
    def combined_coordinates_angstrom(self) -> np.ndarray:
        return np.vstack(
            (
                self.request.solute_coordinates_angstrom,
                *self.molecule_coordinates_angstrom,
            )
        )


MixtureProgress = Callable[[Mapping[str, Any]], None]


class SeraphMixtureBuilder:
    """Interleave exact component counts while reusing single-species SERAPH."""

    def __init__(
        self,
        request: SeraphMixtureRequest,
        *,
        progress: MixtureProgress | None = None,
    ) -> None:
        self.request = request
        self.progress = progress

    def build(self) -> SeraphMixtureBuild:
        schedule = _balanced_component_schedule(self.request.components)
        placed_coordinates: list[np.ndarray] = []
        placed_components: list[int] = []
        builds: list[SeraphBuild] = []
        elements = list(self.request.solute_elements)
        coordinates = [self.request.solute_coordinates_angstrom]
        charges = [self.request.solute_charges_e]
        for step, component_index in enumerate(schedule, start=1):
            component = self.request.components[component_index]
            single_request = SeraphRequest(
                solute_elements=tuple(elements),
                solute_coordinates_angstrom=np.vstack(coordinates),
                solute_charges_e=np.concatenate(charges),
                solvent=component.template,
                solute_charge=int(round(float(np.sum(np.concatenate(charges))))),
                target_count=1,
                dielectric=self.request.dielectric,
                vacuum_search=self.request.vacuum_search,
                quality=self.request.quality,
                candidates_per_step=self.request.candidates_per_step,
                wall_factor=self.request.wall_factor,
                seed=self.request.seed + step - 1,
                compute_backend=self.request.compute_backend,
                workers=self.request.workers,
            )
            build = SeraphBuilder(single_request).build()
            if build.molecule_count != 1:
                raise RuntimeError(
                    f"SERAPH could not place mixture component {component.template.name}"
                )
            molecule = np.asarray(
                build.solvent_coordinates_angstrom[0], dtype=float
            )
            placed_coordinates.append(molecule)
            placed_components.append(component_index)
            builds.append(build)
            elements.extend(component.template.elements)
            coordinates.append(molecule)
            charges.append(component.template.charges_e)
            if self.progress is not None:
                self.progress(
                    {
                        "schema": "matrix.seraph.mixture_progress.v1",
                        "current": step,
                        "target": len(schedule),
                        "component": component.template.name,
                        "role": component.role,
                    }
                )
        counts = [
            placed_components.count(index)
            for index in range(len(self.request.components))
        ]
        total = max(1, len(schedule))
        handoff = {
            "schema": "matrix.seraph.mixture_handoff.v1",
            "owner": "SERAPH",
            "boundary_conditions": "NPBC",
            "continuity_contract": "nano-matrix.scientific-contract.v1",
            "total_charge": self.request.total_charge,
            "components": [
                {
                    "name": component.template.name,
                    "role": component.role,
                    "charge": component.template.charge,
                    "target_count": component.count,
                    "realized_count": counts[index],
                    "realized_mole_fraction": counts[index] / total,
                    "source": component.template.source,
                }
                for index, component in enumerate(self.request.components)
            ],
            "schedule": list(schedule),
            "electrostatics": "ZAFF Gaussian-erf all-pairs charge penetration",
            "short_range": "ZAFF Exp-PE",
        }
        return SeraphMixtureBuild(
            request=self.request,
            molecule_coordinates_angstrom=tuple(placed_coordinates),
            molecule_component_indices=tuple(placed_components),
            component_builds=tuple(builds),
            handoff=handoff,
        )


def _balanced_component_schedule(
    components: tuple[SeraphComponent, ...],
) -> tuple[int, ...]:
    targets = np.asarray([component.count for component in components], dtype=int)
    placed = np.zeros(len(components), dtype=int)
    schedule: list[int] = []
    total = int(np.sum(targets))
    for position in range(1, total + 1):
        deficit = position * targets / total - placed
        deficit[placed >= targets] = -np.inf
        selected = int(np.argmax(deficit))
        placed[selected] += 1
        schedule.append(selected)
    return tuple(schedule)


def write_seraph_mixture_build(
    build: SeraphMixtureBuild,
    output_directory: Path | str,
) -> dict[str, str]:
    """Write one heterogeneous XYZ plus the exact composition manifest."""

    directory = Path(output_directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    xyz_path = directory / "seraph-mixture.xyz"
    manifest_path = directory / "seraph-mixture.json"
    coordinates = build.combined_coordinates_angstrom
    lines = [
        str(len(build.combined_elements)),
        (
            f"SERAPH mixture molecules={build.molecule_count} "
            f"charge={build.request.total_charge} NPBC"
        ),
    ]
    lines.extend(
        f"{symbol:<3s} {xyz[0]: .12f} {xyz[1]: .12f} {xyz[2]: .12f}"
        for symbol, xyz in zip(build.combined_elements, coordinates, strict=True)
    )
    xyz_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload = {
        "schema": build.schema,
        "molecule_count": build.molecule_count,
        "molecule_component_indices": list(build.molecule_component_indices),
        "handoff": dict(build.handoff),
        "final_xyz": str(xyz_path),
    }
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {"final_xyz": str(xyz_path), "manifest": str(manifest_path)}


__all__ = [
    "SERAPH_MIXTURE_BUILD_SCHEMA",
    "SERAPH_MIXTURE_REQUEST_SCHEMA",
    "SeraphComponent",
    "SeraphMixtureBuild",
    "SeraphMixtureBuilder",
    "SeraphMixtureRequest",
    "write_seraph_mixture_build",
]
