"""Finite nonperiodic surface preparation and adsorption studies for SERAPH.

SERAPH owns the construction workflow only.  ZAFF owns the one-sided
interfacial reaction field and all production energetics.  Cutting a finite
solid is an explicit preparation operation: the selected atom set is frozen
before any energy, optimization, sampling, or dynamics evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from matrix_chem import write_xyz
from matrix_chem.topology.covalent_radii import covalent_radius
from matrix_chem.topology.elements import atomic_number
from matrix_core import atomic_json_write, atomic_output_path, atomic_write_text
from matrix_zaff import (
    PlanarDielectricInterface,
    attach_interfacial_pcm_reaction_field,
    interfacial_pcm_to_record,
)
from matrix_zaff.nonbonded import BOHR_TO_ANGSTROM


SERAPH_SURFACE_REQUEST_SCHEMA = "matrix.seraph.surface_request.v1"
SERAPH_SURFACE_BUILD_SCHEMA = "matrix.seraph.surface_build.v1"
SERAPH_SURFACE_HANDOFF_SCHEMA = "matrix.seraph.surface_handoff.v1"


def _vector(value: Any, label: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or np.any(~np.isfinite(result)):
        raise ValueError(f"{label} must be a finite Cartesian vector")
    return result.copy()


def _coordinates(value: Any, count: int, label: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (count, 3) or np.any(~np.isfinite(result)):
        raise ValueError(f"{label} must have shape ({count}, 3)")
    return result.copy()


def _charges(value: Any, count: int, label: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (count,) or np.any(~np.isfinite(result)):
        raise ValueError(f"{label} must have shape ({count},)")
    return result.copy()


def _unit(value: Any, label: str) -> np.ndarray:
    result = _vector(value, label)
    length = float(np.linalg.norm(result))
    if length <= 1.0e-14:
        raise ValueError(f"{label} cannot be zero")
    return result / length


def _readonly(*arrays: np.ndarray) -> None:
    for array in arrays:
        array.setflags(write=False)


@dataclass(frozen=True)
class SurfaceCutRequest:
    """Select a finite explicit surface layer from a solid structure.

    ``normal`` points out of the solid.  ``explicit_depth_angstrom`` is
    measured inward from the outermost atom.  The plane separating explicit
    and implicit material is placed below the retained layer; the residual
    substrate therefore exists on the negative side only.
    """

    solid_elements: tuple[str, ...]
    solid_coordinates_angstrom: np.ndarray
    solid_charges_e: np.ndarray
    normal: np.ndarray
    explicit_depth_angstrom: float
    substrate_dielectric: float
    exclusion_gap_angstrom: float = 0.05
    surface_layer_tolerance_angstrom: float = 0.35
    minimum_explicit_atoms: int = 1
    schema: str = SERAPH_SURFACE_REQUEST_SCHEMA

    def __post_init__(self) -> None:
        elements = tuple(str(value) for value in self.solid_elements)
        if not elements:
            raise ValueError("a SERAPH surface needs at least one solid atom")
        xyz = _coordinates(
            self.solid_coordinates_angstrom, len(elements), "solid coordinates"
        )
        charges = _charges(self.solid_charges_e, len(elements), "solid charges")
        normal = _unit(self.normal, "surface normal")
        depth = float(self.explicit_depth_angstrom)
        gap = float(self.exclusion_gap_angstrom)
        tolerance = float(self.surface_layer_tolerance_angstrom)
        dielectric = float(self.substrate_dielectric)
        minimum = int(self.minimum_explicit_atoms)
        if not np.isfinite(depth) or depth <= gap:
            raise ValueError("explicit surface depth must exceed the exclusion gap")
        if not np.isfinite(gap) or gap < 0.0:
            raise ValueError("surface exclusion gap cannot be negative")
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("surface-layer tolerance cannot be negative")
        if not np.isfinite(dielectric) or dielectric < 1.0:
            raise ValueError("substrate dielectric must be finite and at least one")
        if minimum < 1:
            raise ValueError("minimum explicit atom count must be positive")
        _readonly(xyz, charges, normal)
        object.__setattr__(self, "solid_elements", elements)
        object.__setattr__(self, "solid_coordinates_angstrom", xyz)
        object.__setattr__(self, "solid_charges_e", charges)
        object.__setattr__(self, "normal", normal)
        object.__setattr__(self, "explicit_depth_angstrom", depth)
        object.__setattr__(self, "substrate_dielectric", dielectric)
        object.__setattr__(self, "exclusion_gap_angstrom", gap)
        object.__setattr__(self, "surface_layer_tolerance_angstrom", tolerance)
        object.__setattr__(self, "minimum_explicit_atoms", minimum)


@dataclass(frozen=True)
class SeraphSurfaceCut:
    elements: tuple[str, ...]
    coordinates_angstrom: np.ndarray
    charges_e: np.ndarray
    source_atom_indices: np.ndarray
    surface_atom_indices: np.ndarray
    interface: PlanarDielectricInterface
    exposed_level_angstrom: float
    interface_level_angstrom: float
    preparation: Mapping[str, Any]

    def __post_init__(self) -> None:
        xyz = _coordinates(self.coordinates_angstrom, len(self.elements), "cut coordinates")
        charges = _charges(self.charges_e, len(self.elements), "cut charges")
        source = np.asarray(self.source_atom_indices, dtype=np.int64)
        surface = np.asarray(self.surface_atom_indices, dtype=np.int64)
        if source.shape != (len(self.elements),):
            raise ValueError("source atom indices have the wrong shape")
        if surface.ndim != 1 or np.any(surface < 0) or np.any(surface >= len(self.elements)):
            raise ValueError("surface atom indices are invalid")
        self.interface.validate_explicit_coordinates(
            xyz / BOHR_TO_ANGSTROM
        )
        _readonly(xyz, charges, source, surface)
        object.__setattr__(self, "coordinates_angstrom", xyz)
        object.__setattr__(self, "charges_e", charges)
        object.__setattr__(self, "source_atom_indices", source)
        object.__setattr__(self, "surface_atom_indices", surface)
        object.__setattr__(self, "preparation", dict(self.preparation))


def cut_solid_surface(request: SurfaceCutRequest) -> SeraphSurfaceCut:
    """Freeze an explicit surface layer and construct its one-sided interface."""

    projections = request.solid_coordinates_angstrom @ request.normal
    exposed = float(np.max(projections))
    interface_level = exposed - request.explicit_depth_angstrom
    keep = projections > interface_level + request.exclusion_gap_angstrom
    selected = np.flatnonzero(keep)
    if len(selected) < request.minimum_explicit_atoms:
        raise ValueError(
            "surface cut retains fewer atoms than minimum_explicit_atoms"
        )
    selected_xyz = request.solid_coordinates_angstrom[selected]
    selected_projection = projections[selected]
    local_surface = np.flatnonzero(
        selected_projection
        >= exposed - request.surface_layer_tolerance_angstrom
    )
    if not len(local_surface):
        local_surface = np.asarray((int(np.argmax(selected_projection)),))

    centroid = np.mean(request.solid_coordinates_angstrom, axis=0)
    origin = centroid + (
        interface_level - float(centroid @ request.normal)
    ) * request.normal
    interface = PlanarDielectricInterface.from_angstrom(
        origin,
        request.normal,
        request.substrate_dielectric,
        exclusion_gap_angstrom=request.exclusion_gap_angstrom,
    )
    return SeraphSurfaceCut(
        elements=tuple(request.solid_elements[index] for index in selected),
        coordinates_angstrom=selected_xyz,
        charges_e=request.solid_charges_e[selected],
        source_atom_indices=selected,
        surface_atom_indices=local_surface,
        interface=interface,
        exposed_level_angstrom=exposed,
        interface_level_angstrom=interface_level,
        preparation={
            "operation": "frozen_surface_cut",
            "energetic_topology_changes": False,
            "boundary_conditions": "NON_PERIODIC",
            "implicit_bulk_side": "NEGATIVE",
            "explicit_region_side": "POSITIVE",
            "removed_atom_count": int(len(request.solid_elements) - len(selected)),
            "retained_atom_count": int(len(selected)),
        },
    )


@dataclass(frozen=True)
class AdsorbateTemplate:
    name: str
    elements: tuple[str, ...]
    coordinates_angstrom: np.ndarray
    charges_e: np.ndarray
    anchor_atom: int = 0

    def __post_init__(self) -> None:
        elements = tuple(str(value) for value in self.elements)
        if not self.name.strip() or not elements:
            raise ValueError("an adsorbate needs a name and atoms")
        xyz = _coordinates(
            self.coordinates_angstrom, len(elements), "adsorbate coordinates"
        )
        charges = _charges(self.charges_e, len(elements), "adsorbate charges")
        anchor = int(self.anchor_atom)
        if anchor < 0 or anchor >= len(elements):
            raise ValueError("adsorbate anchor atom is invalid")
        xyz -= xyz[anchor]
        _readonly(xyz, charges)
        object.__setattr__(self, "elements", elements)
        object.__setattr__(self, "coordinates_angstrom", xyz)
        object.__setattr__(self, "charges_e", charges)
        object.__setattr__(self, "anchor_atom", anchor)


@dataclass(frozen=True)
class SurfaceSite:
    label: str
    kind: str
    coordinate_angstrom: np.ndarray
    source_surface_atoms: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        coordinate = _vector(self.coordinate_angstrom, "surface-site coordinate")
        if not self.label.strip():
            raise ValueError("surface-site label cannot be empty")
        _readonly(coordinate)
        object.__setattr__(self, "coordinate_angstrom", coordinate)
        object.__setattr__(
            self, "source_surface_atoms", tuple(int(v) for v in self.source_surface_atoms)
        )


def _covalent_cutoff(element_a: str, element_b: str) -> float:
    number_a = atomic_number(element_a)
    number_b = atomic_number(element_b)
    radius_a = None if number_a is None else covalent_radius(number_a)
    radius_b = None if number_b is None else covalent_radius(number_b)
    return 1.35 * float((radius_a or 1.0) + (radius_b or 1.0))


def automatic_surface_sites(
    cut: SeraphSurfaceCut,
    *,
    include_atop: bool = True,
    include_bridge: bool = True,
    maximum_sites: int = 128,
) -> tuple[SurfaceSite, ...]:
    """Generate deterministic atop and local bridge trial sites."""

    if maximum_sites < 1:
        raise ValueError("maximum surface-site count must be positive")
    surface = np.asarray(cut.surface_atom_indices, dtype=int)
    xyz = cut.coordinates_angstrom
    sites: list[SurfaceSite] = []
    if include_atop:
        for local_index in surface:
            sites.append(
                SurfaceSite(
                    f"atop-{int(cut.source_atom_indices[local_index])}",
                    "atop",
                    xyz[local_index],
                    (int(local_index),),
                )
            )
    if include_bridge:
        normal = cut.interface.normal
        for offset, left in enumerate(surface):
            for right in surface[offset + 1 :]:
                delta = xyz[right] - xyz[left]
                tangential = delta - float(delta @ normal) * normal
                if float(np.linalg.norm(tangential)) <= _covalent_cutoff(
                    cut.elements[left], cut.elements[right]
                ):
                    sites.append(
                        SurfaceSite(
                            (
                                f"bridge-{int(cut.source_atom_indices[left])}-"
                                f"{int(cut.source_atom_indices[right])}"
                            ),
                            "bridge",
                            0.5 * (xyz[left] + xyz[right]),
                            (int(left), int(right)),
                        )
                    )
    sites.sort(key=lambda item: (item.kind, item.label))
    return tuple(sites[: int(maximum_sites)])


@dataclass(frozen=True)
class SurfaceDiffusionRequest:
    start_site: SurfaceSite
    end_site: SurfaceSite
    images: int = 9

    def __post_init__(self) -> None:
        if int(self.images) < 2:
            raise ValueError("a diffusion path needs at least two images")
        object.__setattr__(self, "images", int(self.images))


@dataclass(frozen=True)
class SeraphSurfaceStudyRequest:
    cut: SeraphSurfaceCut
    adsorbate: AdsorbateTemplate
    adsorption_height_angstrom: float
    sites: tuple[SurfaceSite, ...] = ()
    diffusion_paths: tuple[SurfaceDiffusionRequest, ...] = ()
    include_atop_sites: bool = True
    include_bridge_sites: bool = True
    maximum_sites: int = 128
    freeze_explicit_solid: bool = True
    schema: str = SERAPH_SURFACE_REQUEST_SCHEMA

    def __post_init__(self) -> None:
        height = float(self.adsorption_height_angstrom)
        if not np.isfinite(height) or height <= 0.0:
            raise ValueError("adsorption height must be positive")
        object.__setattr__(self, "adsorption_height_angstrom", height)
        object.__setattr__(self, "sites", tuple(self.sites))
        object.__setattr__(self, "diffusion_paths", tuple(self.diffusion_paths))


@dataclass(frozen=True)
class SurfaceConfiguration:
    label: str
    site_kind: str
    elements: tuple[str, ...]
    coordinates_angstrom: np.ndarray
    charges_e: np.ndarray
    adsorbate_atom_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        elements = tuple(str(value) for value in self.elements)
        xyz = _coordinates(
            self.coordinates_angstrom, len(elements), "surface configuration"
        )
        charges = _charges(
            self.charges_e, len(elements), "surface-configuration charges"
        )
        mobile = tuple(int(value) for value in self.adsorbate_atom_indices)
        if any(value < 0 or value >= len(elements) for value in mobile):
            raise ValueError("adsorbate atom indices are invalid")
        _readonly(xyz, charges)
        object.__setattr__(self, "elements", elements)
        object.__setattr__(self, "coordinates_angstrom", xyz)
        object.__setattr__(self, "charges_e", charges)
        object.__setattr__(self, "adsorbate_atom_indices", mobile)


@dataclass(frozen=True)
class SurfaceDiffusionPath:
    label: str
    reaction_coordinate: np.ndarray
    images_angstrom: np.ndarray
    interpolation: str = "QUINTIC_SMOOTHERSTEP_C2"

    def __post_init__(self) -> None:
        coordinate = np.asarray(self.reaction_coordinate, dtype=float)
        images = np.asarray(self.images_angstrom, dtype=float)
        if (
            coordinate.ndim != 1
            or len(coordinate) < 2
            or images.ndim != 3
            or images.shape[0] != len(coordinate)
            or images.shape[2] != 3
            or np.any(~np.isfinite(coordinate))
            or np.any(~np.isfinite(images))
        ):
            raise ValueError("surface diffusion path arrays are invalid")
        if not np.all(np.diff(coordinate) > 0.0):
            raise ValueError("surface reaction coordinate must increase strictly")
        _readonly(coordinate, images)
        object.__setattr__(self, "reaction_coordinate", coordinate)
        object.__setattr__(self, "images_angstrom", images)


@dataclass(frozen=True)
class SeraphSurfaceStudy:
    cut: SeraphSurfaceCut
    configurations: tuple[SurfaceConfiguration, ...]
    diffusion_paths: tuple[SurfaceDiffusionPath, ...]
    handoff: Mapping[str, Any]
    schema: str = SERAPH_SURFACE_BUILD_SCHEMA


def _adsorbate_at(
    cut: SeraphSurfaceCut,
    adsorbate: AdsorbateTemplate,
    site_coordinate: np.ndarray,
    height: float,
) -> np.ndarray:
    return (
        adsorbate.coordinates_angstrom
        + np.asarray(site_coordinate, dtype=float)
        + float(height) * cut.interface.normal
    )


class SeraphSurfaceBuilder:
    """Prepare adsorption configurations and C2 surface-diffusion paths."""

    def __init__(self, request: SeraphSurfaceStudyRequest) -> None:
        self.request = request

    def build(self) -> SeraphSurfaceStudy:
        request = self.request
        sites = request.sites or automatic_surface_sites(
            request.cut,
            include_atop=request.include_atop_sites,
            include_bridge=request.include_bridge_sites,
            maximum_sites=request.maximum_sites,
        )
        if not sites:
            raise ValueError("SERAPH could not generate any adsorption site")
        solid_count = len(request.cut.elements)
        all_elements = request.cut.elements + request.adsorbate.elements
        all_charges = np.concatenate(
            (request.cut.charges_e, request.adsorbate.charges_e)
        )
        configurations: list[SurfaceConfiguration] = []
        for site in sites:
            adsorbate_xyz = _adsorbate_at(
                request.cut,
                request.adsorbate,
                site.coordinate_angstrom,
                request.adsorption_height_angstrom,
            )
            xyz = np.vstack((request.cut.coordinates_angstrom, adsorbate_xyz))
            request.cut.interface.validate_explicit_coordinates(
                xyz / BOHR_TO_ANGSTROM
            )
            configurations.append(
                SurfaceConfiguration(
                    label=f"{request.adsorbate.name}@{site.label}",
                    site_kind=site.kind,
                    elements=all_elements,
                    coordinates_angstrom=xyz,
                    charges_e=all_charges.copy(),
                    adsorbate_atom_indices=tuple(
                        range(solid_count, len(all_elements))
                    ),
                )
            )

        diffusion_paths: list[SurfaceDiffusionPath] = []
        for path in request.diffusion_paths:
            u = np.linspace(0.0, 1.0, path.images)
            smooth = 6.0 * u**5 - 15.0 * u**4 + 10.0 * u**3
            centers = (
                (1.0 - smooth[:, None]) * path.start_site.coordinate_angstrom
                + smooth[:, None] * path.end_site.coordinate_angstrom
            )
            images = np.stack(
                [
                    np.vstack(
                        (
                            request.cut.coordinates_angstrom,
                            _adsorbate_at(
                                request.cut,
                                request.adsorbate,
                                center,
                                request.adsorption_height_angstrom,
                            ),
                        )
                    )
                    for center in centers
                ]
            )
            diffusion_paths.append(
                SurfaceDiffusionPath(
                    label=f"{path.start_site.label}--{path.end_site.label}",
                    reaction_coordinate=u,
                    images_angstrom=images,
                )
            )

        gaussian_widths_bohr = np.asarray(
            [
                float(
                    covalent_radius(atomic_number(element) or 0)
                    or 0.75
                )
                / BOHR_TO_ANGSTROM
                for element in all_elements
            ]
        )
        interface_record = interfacial_pcm_to_record(
            request.cut.interface,
            gaussian_widths_bohr=gaussian_widths_bohr,
        )
        seed_model = attach_interfacial_pcm_reaction_field(
            {
                "boundary_conditions": "NON_PERIODIC",
                "electrostatics": "GAUSSIAN_ERF_PENETRATION_ALL_PAIRS",
            },
            request.cut.interface,
            gaussian_widths_bohr=gaussian_widths_bohr,
        )
        handoff = {
            "schema": SERAPH_SURFACE_HANDOFF_SCHEMA,
            "boundary_conditions": "NON_PERIODIC",
            "surface_model": "FINITE_EXPLICIT_LAYER_PLUS_ONE_SIDED_IMPLICIT_BULK",
            "implicit_bulk_side": "NEGATIVE",
            "interface": interface_record,
            "zaff_seed_model_overlay": seed_model,
            "electrostatics": "GAUSSIAN_ERF_PENETRATION_ALL_PAIRS",
            "physical_cutoffs": "NONE",
            "fixed_atom_indices": (
                list(range(solid_count)) if request.freeze_explicit_solid else []
            ),
            "mobile_atom_indices": list(range(solid_count, len(all_elements))),
            "adsorption_configuration_count": len(configurations),
            "diffusion_path_count": len(diffusion_paths),
            "diffusion_interpolation": "QUINTIC_SMOOTHERSTEP_C2",
            "electronic_backend": "PROVIDER_NEUTRAL_VIA_LINK",
            "recommended_consumers": [
                "geometry_optimization",
                "constrained_scan",
                "NEB_or_string_method",
                "GA",
                "MC",
                "MD",
            ],
        }
        return SeraphSurfaceStudy(
            cut=request.cut,
            configurations=tuple(configurations),
            diffusion_paths=tuple(diffusion_paths),
            handoff=handoff,
        )


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    atomic_json_write(path, dict(value))


def _write_xyz_atomic(
    path: Path,
    elements: Sequence[str],
    coordinates: np.ndarray,
    *,
    comment: str,
) -> None:
    with atomic_output_path(path) as temporary:
        write_xyz(temporary, elements, coordinates, comment=comment)


def write_seraph_surface_study(
    study: SeraphSurfaceStudy, directory: Path | str
) -> dict[str, str]:
    """Write explicit configurations, diffusion trajectories, and handoff."""

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    cut_path = root / "seraph-surface-cut.xyz"
    _write_xyz_atomic(
        cut_path,
        study.cut.elements,
        study.cut.coordinates_angstrom,
        comment="SERAPH frozen explicit surface layer; NPBC",
    )
    configuration_paths: list[str] = []
    for index, configuration in enumerate(study.configurations, start=1):
        path = root / f"seraph-adsorption-{index:04d}.xyz"
        _write_xyz_atomic(
            path,
            configuration.elements,
            configuration.coordinates_angstrom,
            comment=configuration.label,
        )
        configuration_paths.append(str(path))
    diffusion_paths: list[str] = []
    for index, path_record in enumerate(study.diffusion_paths, start=1):
        path = root / f"seraph-diffusion-{index:04d}.xyz"
        blocks: list[str] = []
        elements = study.configurations[0].elements
        for coordinate, image in zip(
            path_record.reaction_coordinate, path_record.images_angstrom
        ):
            blocks.extend(
                [
                    str(len(elements)),
                    (
                        f"{path_record.label}; reaction_coordinate="
                        f"{float(coordinate):.12g}; interpolation={path_record.interpolation}"
                    ),
                    *(
                        f"{element:2s} {x:15.8f} {y:15.8f} {z:15.8f}"
                        for element, (x, y, z) in zip(elements, image)
                    ),
                ]
            )
        atomic_write_text(path, "\n".join(blocks) + "\n")
        diffusion_paths.append(str(path))
    manifest_path = root / "seraph-surface-study.json"
    _atomic_json(
        manifest_path,
        {
            "schema": study.schema,
            "preparation": dict(study.cut.preparation),
            "surface_cut_xyz": str(cut_path),
            "configuration_paths": configuration_paths,
            "diffusion_paths": diffusion_paths,
            "configuration_count": len(configuration_paths),
            "diffusion_path_count": len(diffusion_paths),
            "source_atom_indices": study.cut.source_atom_indices.tolist(),
            "surface_atom_indices": study.cut.surface_atom_indices.tolist(),
            "handoff": dict(study.handoff),
        },
    )
    return {
        "manifest": str(manifest_path),
        "surface_cut_xyz": str(cut_path),
        "configuration_paths": configuration_paths,
        "diffusion_paths": diffusion_paths,
    }


__all__ = [
    "SERAPH_SURFACE_BUILD_SCHEMA",
    "SERAPH_SURFACE_HANDOFF_SCHEMA",
    "SERAPH_SURFACE_REQUEST_SCHEMA",
    "AdsorbateTemplate",
    "SeraphSurfaceBuilder",
    "SeraphSurfaceCut",
    "SeraphSurfaceStudy",
    "SeraphSurfaceStudyRequest",
    "SurfaceConfiguration",
    "SurfaceCutRequest",
    "SurfaceDiffusionPath",
    "SurfaceDiffusionRequest",
    "SurfaceSite",
    "automatic_surface_sites",
    "cut_solid_surface",
    "write_seraph_surface_study",
]
