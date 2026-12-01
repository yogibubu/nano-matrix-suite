"""General soft coverage of directional interaction orientations.

The objects in this module describe geometry and diversity only.  They never
modify a physical energy and they do not define first-shell feasibility.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import atan2, cos, pi, sin
from typing import Mapping, Sequence

import numpy as np


_TOLERANCE = 1.0e-10


@dataclass(frozen=True)
class InteractionOrientationSite:
    """A directional interaction site expressed in a solute-local frame."""

    name: str
    kind: str
    atom_indices: tuple[int, ...]
    frame_atom_indices: tuple[int, ...] = ()
    azimuth_sectors: int = 8
    polar_sectors: int = 1
    azimuth_symmetry_number: int = 1
    equivalent_faces: bool = False
    exposed_faces: tuple[int, ...] = (-1, 1)
    approach_distance_angstrom: float = 2.4
    maximum_contact_distance_angstrom: float = 3.6
    equivalence_label: str = ""

    def __post_init__(self) -> None:
        kind = self.normalized_kind
        required = 2 if kind == "pi-bond" else 3 if kind in {"ring", "surface"} else 1
        if (
            not self.name.strip()
            or len(self.atom_indices) < required
            or len(set(self.atom_indices)) != len(self.atom_indices)
            or min(self.atom_indices, default=-1) < 0
            or len(set(self.frame_atom_indices)) != len(self.frame_atom_indices)
            or min(self.frame_atom_indices, default=0) < 0
            or self.azimuth_sectors < 1
            or self.polar_sectors < 1
            or self.azimuth_symmetry_number < 1
            or self.azimuth_sectors % self.azimuth_symmetry_number
            or any(face not in {-1, 1} for face in self.exposed_faces)
            or not self.exposed_faces
            or not np.isfinite(self.approach_distance_angstrom)
            or self.approach_distance_angstrom <= 0.0
            or not np.isfinite(self.maximum_contact_distance_angstrom)
            or self.maximum_contact_distance_angstrom <= 0.0
        ):
            raise ValueError("invalid directional interaction site")

    @property
    def normalized_kind(self) -> str:
        kind = self.kind.strip().lower().replace("_", "-")
        aliases = {
            "alkene": "pi-bond",
            "double-bond": "pi-bond",
            "pi": "pi-bond",
            "aromatic-ring": "ring",
            "planar-ring": "ring",
            "atomic": "atom",
            "adsorption-site": "surface",
        }
        kind = aliases.get(kind, kind)
        if kind not in {"pi-bond", "ring", "atom", "surface"}:
            raise ValueError(f"unknown directional interaction-site kind: {self.kind}")
        return kind

    @property
    def canonical_name(self) -> str:
        return self.equivalence_label.strip() or self.name.strip()

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["kind"] = self.normalized_kind
        return result

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "InteractionOrientationSite":
        return cls(
            name=str(value["name"]),
            kind=str(value["kind"]),
            atom_indices=tuple(int(item) for item in value["atom_indices"]),  # type: ignore[arg-type]
            frame_atom_indices=tuple(
                int(item) for item in value.get("frame_atom_indices", ())
            ),
            azimuth_sectors=int(value.get("azimuth_sectors", 8)),
            polar_sectors=int(value.get("polar_sectors", 1)),
            azimuth_symmetry_number=int(
                value.get("azimuth_symmetry_number", 1)
            ),
            equivalent_faces=bool(value.get("equivalent_faces", False)),
            exposed_faces=tuple(int(item) for item in value.get("exposed_faces", (-1, 1))),
            approach_distance_angstrom=float(
                value.get("approach_distance_angstrom", 2.4)
            ),
            maximum_contact_distance_angstrom=float(
                value.get("maximum_contact_distance_angstrom", 3.6)
            ),
            equivalence_label=str(value.get("equivalence_label", "")),
        )


@dataclass(frozen=True)
class OrientationStratum:
    """One canonical approach basin and its steric accessibility."""

    site_name: str
    label: str
    direction: tuple[float, float, float]
    accessibility: float
    face: int
    azimuth_sector: int
    polar_sector: int


@dataclass(frozen=True)
class OrientationAssignment:
    """Assignment of one probe position to a local interaction basin."""

    site_name: str
    label: str
    active: bool
    contact_score: float
    distance_angstrom: float
    accessibility: float
    face: int
    azimuth_sector: int
    polar_sector: int


@dataclass(frozen=True)
class OrientationMigration:
    """Change of a categorical orientation signature after refinement."""

    initial_signature: str
    final_signature: str
    status: str


@dataclass(frozen=True)
class DirectionalPoseSeed:
    """One rigid moving-fragment pose assigned to an orientation basin."""

    site_name: str
    basin_label: str
    translation_angstrom: tuple[float, float, float]
    rotation_matrix: tuple[tuple[float, float, float], ...]
    guidance_score: float


def directional_pose_seeds(
    fixed_coordinates_angstrom: Sequence[Sequence[float]],
    site: InteractionOrientationSite | Mapping[str, object],
    moving_coordinates_angstrom: Sequence[Sequence[float]],
    *,
    moving_anchor_index: int,
    moving_direction_origin_index: int,
    twist_angles_radian: Sequence[float] = (0.0,),
    occluder_radii_angstrom: Sequence[float] | None = None,
    probe_radius_angstrom: float = 1.2,
    minimum_accessibility: float = 0.05,
) -> tuple[DirectionalPoseSeed, ...]:
    """Place an arbitrary rigid fragment in every accessible local basin.

    ``moving_direction_origin_index -> moving_anchor_index`` defines the
    moving interaction direction.  This can describe a donor bond, molecular
    dipole, coordination vector or adsorbate axis; no element or solvent
    identity is assumed.
    """

    fixed = _coordinates(fixed_coordinates_angstrom)
    moving = _coordinates(moving_coordinates_angstrom)
    definition = _site(site)
    anchor = int(moving_anchor_index)
    origin = int(moving_direction_origin_index)
    twists = tuple(float(value) for value in twist_angles_radian)
    if (
        anchor < 0
        or origin < 0
        or anchor >= len(moving)
        or origin >= len(moving)
        or anchor == origin
        or not twists
        or any(not np.isfinite(value) for value in twists)
    ):
        raise ValueError("invalid moving-fragment direction or twist angles")
    source = _unit(moving[anchor] - moving[origin])
    center = np.mean(fixed[list(definition.atom_indices)], axis=0)
    seeds = []
    for stratum in interaction_orientation_strata(
        fixed,
        definition,
        occluder_radii_angstrom=occluder_radii_angstrom,
        probe_radius_angstrom=probe_radius_angstrom,
        minimum_accessibility=minimum_accessibility,
    ):
        direction = np.asarray(stratum.direction, dtype=float)
        aligned = _axis_rotation(source, -direction)
        for twist in twists:
            rotation = _axis_angle_rotation(direction, twist) @ aligned
            oriented = moving @ rotation.T
            target = center + definition.approach_distance_angstrom * direction
            translation = target - oriented[anchor]
            seeds.append(
                DirectionalPoseSeed(
                    site_name=definition.canonical_name,
                    basin_label=stratum.label,
                    translation_angstrom=tuple(float(value) for value in translation),
                    rotation_matrix=tuple(
                        tuple(float(value) for value in row) for row in rotation
                    ),
                    guidance_score=stratum.accessibility,
                )
            )
    return tuple(seeds)


def interaction_orientation_strata(
    coordinates_angstrom: Sequence[Sequence[float]],
    site: InteractionOrientationSite | Mapping[str, object],
    *,
    occluder_radii_angstrom: Sequence[float] | None = None,
    probe_radius_angstrom: float = 1.2,
    minimum_accessibility: float = 0.0,
) -> tuple[OrientationStratum, ...]:
    """Enumerate accessible local basins without using a solvent identity."""

    definition = _site(site)
    coordinates = _coordinates(coordinates_angstrom)
    center, x_axis, y_axis, z_axis = _local_frame(coordinates, definition)
    if (
        not np.isfinite(probe_radius_angstrom)
        or probe_radius_angstrom < 0.0
        or not 0.0 <= minimum_accessibility <= 1.0
    ):
        raise ValueError("invalid orientation accessibility settings")
    radii = (
        np.zeros(len(coordinates), dtype=float)
        if occluder_radii_angstrom is None
        else np.asarray(occluder_radii_angstrom, dtype=float).reshape(-1)
    )
    if len(radii) != len(coordinates) or np.any(~np.isfinite(radii)) or np.any(radii < 0.0):
        raise ValueError("occluder radii must match the coordinate array")

    strata: dict[str, OrientationStratum] = {}
    kind = definition.normalized_kind
    faces = (
        (0,)
        if kind == "atom"
        else (0,)
        if kind == "pi-bond" and definition.equivalent_faces
        else definition.exposed_faces
    )
    for face in faces:
        for polar in range(definition.polar_sectors):
            for azimuth in range(definition.azimuth_sectors):
                direction = _stratum_direction(
                    definition,
                    x_axis,
                    y_axis,
                    z_axis,
                    face=face,
                    polar=polar,
                    azimuth=azimuth,
                )
                label = _basin_label(definition, face, polar, azimuth)
                accessibility = _direction_accessibility(
                    coordinates,
                    center,
                    direction,
                    definition,
                    radii,
                    probe_radius_angstrom,
                )
                if accessibility + _TOLERANCE < minimum_accessibility:
                    continue
                candidate = OrientationStratum(
                    site_name=definition.canonical_name,
                    label=label,
                    direction=tuple(float(value) for value in direction),
                    accessibility=accessibility,
                    face=face,
                    azimuth_sector=_canonical_azimuth(definition, azimuth),
                    polar_sector=polar,
                )
                previous = strata.get(label)
                if previous is None or candidate.accessibility > previous.accessibility:
                    strata[label] = candidate
    return tuple(strata[key] for key in sorted(strata))


def assign_interaction_orientation(
    coordinates_angstrom: Sequence[Sequence[float]],
    site: InteractionOrientationSite | Mapping[str, object],
    probe_position_angstrom: Sequence[float],
    *,
    contact_score: float | None = None,
    active_score_threshold: float = 0.25,
    occluder_radii_angstrom: Sequence[float] | None = None,
    probe_radius_angstrom: float = 1.2,
    compute_accessibility: bool = True,
) -> OrientationAssignment:
    """Assign a probe to a canonical basin in a rigid-covariant local frame."""

    definition = _site(site)
    coordinates = _coordinates(coordinates_angstrom)
    center, x_axis, y_axis, z_axis = _local_frame(coordinates, definition)
    probe = np.asarray(probe_position_angstrom, dtype=float).reshape(-1)
    if len(probe) != 3 or np.any(~np.isfinite(probe)):
        raise ValueError("probe position must contain three finite values")
    vector = probe - center
    distance = float(np.linalg.norm(vector))
    if distance <= _TOLERANCE:
        raise ValueError("probe position coincides with interaction-site center")
    unit = vector / distance
    exponent = float(
        np.clip(
            5.0 * (distance - definition.maximum_contact_distance_angstrom),
            -60.0,
            60.0,
        )
    )
    radial_score = float(1.0 / (1.0 + np.exp(exponent)))
    score = radial_score if contact_score is None else float(contact_score)
    if not np.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("contact score must lie between zero and one")
    if not 0.0 <= active_score_threshold <= 1.0:
        raise ValueError("active score threshold must lie between zero and one")

    azimuth_angle = atan2(float(np.dot(unit, y_axis)), float(np.dot(unit, x_axis)))
    azimuth = int(
        np.floor(((azimuth_angle + 2.0 * pi) % (2.0 * pi)) * definition.azimuth_sectors / (2.0 * pi))
    ) % definition.azimuth_sectors
    kind = definition.normalized_kind
    if kind in {"ring", "surface"}:
        face = 1 if float(np.dot(unit, z_axis)) >= 0.0 else -1
        lateral = float(np.linalg.norm(unit - np.dot(unit, z_axis) * z_axis))
        polar = min(
            definition.polar_sectors - 1,
            int(np.floor(lateral * definition.polar_sectors)),
        )
    elif kind == "atom":
        cosine = float(np.clip(np.dot(unit, z_axis), -1.0, 1.0))
        polar = min(
            definition.polar_sectors - 1,
            int(np.floor((1.0 - cosine) * 0.5 * definition.polar_sectors)),
        )
        face = 0
    elif kind == "pi-bond":
        projection = float(np.dot(unit, z_axis))
        face = 1 if projection >= 0.0 else -1
        polar = min(
            definition.polar_sectors - 1,
            int(np.floor(abs(projection) * definition.polar_sectors)),
        )
    else:
        polar = min(
            definition.polar_sectors - 1,
            int(np.floor(abs(float(np.dot(unit, z_axis))) * definition.polar_sectors)),
        )
        face = 0
    label = _basin_label(definition, face, polar, azimuth)
    if compute_accessibility:
        strata = interaction_orientation_strata(
            coordinates,
            definition,
            occluder_radii_angstrom=occluder_radii_angstrom,
            probe_radius_angstrom=probe_radius_angstrom,
        )
        access_by_label = {
            stratum.label: stratum.accessibility for stratum in strata
        }
        accessibility = float(access_by_label.get(label, 0.0))
    else:
        # Signatures use only the active state, score, distance and canonical
        # label.  Avoid enumerating every accessibility stratum when that
        # diagnostic value cannot affect classification.
        accessibility = 0.0
    active = bool(
        score >= active_score_threshold
        and distance <= definition.maximum_contact_distance_angstrom
        and (
            kind not in {"ring", "surface", "pi-bond"}
            or face in definition.exposed_faces
        )
    )
    return OrientationAssignment(
        site_name=definition.canonical_name,
        label=label if active else "inactive",
        active=active,
        contact_score=score,
        distance_angstrom=distance,
        accessibility=accessibility,
        face=face,
        azimuth_sector=_canonical_azimuth(definition, azimuth),
        polar_sector=polar,
    )


def canonical_solvent_orientation_signature(
    assignments_by_fragment: Sequence[Sequence[OrientationAssignment]],
    *,
    maximum_sites_per_fragment: int = 2,
) -> str:
    """Return a permutation-invariant signature for arbitrary solvent fragments."""

    if maximum_sites_per_fragment < 1:
        raise ValueError("maximum_sites_per_fragment must be positive")
    fragments = []
    for assignments in assignments_by_fragment:
        active = [assignment for assignment in assignments if assignment.active]
        active.sort(
            key=lambda assignment: (
                -assignment.contact_score,
                assignment.distance_angstrom,
                assignment.label,
            )
        )
        labels = sorted(
            {
                f"{assignment.site_name}:{assignment.label}"
                for assignment in active[:maximum_sites_per_fragment]
            }
        )
        fragments.append("&".join(labels) if labels else "unassigned")
    return "|".join(sorted(fragments)) if fragments else "no-fragments"


def interaction_orientation_signature(
    coordinates_angstrom: Sequence[Sequence[float]],
    sites: Sequence[InteractionOrientationSite | Mapping[str, object]],
    probe_atom_groups: Sequence[Sequence[int]],
    *,
    active_score_threshold: float = 0.25,
    maximum_sites_per_fragment: int = 2,
) -> str:
    """Classify arbitrary fragments using all declared probe atoms.

    Probe groups define molecular identity only for canonicalization.  They may
    contain any elements and need not describe water or a protic solvent.
    """

    coordinates = _coordinates(coordinates_angstrom)
    definitions = tuple(_site(site) for site in sites)
    assignments_by_fragment = []
    for group in probe_atom_groups:
        indices = tuple(int(index) for index in group)
        if (
            not indices
            or len(set(indices)) != len(indices)
            or min(indices) < 0
            or max(indices) >= len(coordinates)
        ):
            raise ValueError("probe atom groups must contain valid unique indices")
        best_by_site = []
        for definition in definitions:
            assignments = [
                assign_interaction_orientation(
                    coordinates,
                    definition,
                    coordinates[index],
                    active_score_threshold=active_score_threshold,
                    probe_radius_angstrom=0.0,
                    compute_accessibility=False,
                )
                for index in indices
            ]
            best_by_site.append(
                max(
                    assignments,
                    key=lambda assignment: (
                        assignment.active,
                        assignment.contact_score,
                        -assignment.distance_angstrom,
                    ),
                )
            )
        assignments_by_fragment.append(best_by_site)
    return canonical_solvent_orientation_signature(
        assignments_by_fragment,
        maximum_sites_per_fragment=maximum_sites_per_fragment,
    )


def orientation_migration(
    initial_signature: object,
    final_signature: object,
) -> OrientationMigration:
    """Classify a signature change produced by a later geometry stage."""

    initial = str(initial_signature)
    final = str(final_signature)
    initial_active = initial not in {"", "no-fragments", "unassigned"}
    final_active = final not in {"", "no-fragments", "unassigned"}
    if initial == final:
        status = "stable"
    elif initial_active and final_active:
        status = "migrated"
    elif initial_active:
        status = "lost"
    else:
        status = "appeared"
    return OrientationMigration(initial, final, status)


def _site(
    value: InteractionOrientationSite | Mapping[str, object],
) -> InteractionOrientationSite:
    return (
        value
        if isinstance(value, InteractionOrientationSite)
        else InteractionOrientationSite.from_mapping(value)
    )


def _coordinates(value: Sequence[Sequence[float]]) -> np.ndarray:
    coordinates = np.asarray(value, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1:] != (3,) or np.any(~np.isfinite(coordinates)):
        raise ValueError("coordinates must have shape (atoms, 3) and be finite")
    return coordinates


def _local_frame(
    coordinates: np.ndarray,
    site: InteractionOrientationSite,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    all_indices = site.atom_indices + site.frame_atom_indices
    if max(all_indices, default=-1) >= len(coordinates):
        raise ValueError("interaction site references an atom outside the geometry")
    kind = site.normalized_kind
    site_coordinates = coordinates[list(site.atom_indices)]
    center = np.mean(site_coordinates, axis=0)
    if kind == "pi-bond":
        z_axis = _unit(site_coordinates[1] - site_coordinates[0])
        x_axis = _perpendicular_reference(coordinates, center, z_axis, site)
    elif kind in {"ring", "surface"}:
        x_axis = _unit(site_coordinates[0] - center)
        normal = None
        for index in range(1, len(site_coordinates) - 1):
            trial = np.cross(
                site_coordinates[index] - center,
                site_coordinates[index + 1] - center,
            )
            if np.linalg.norm(trial) > _TOLERANCE:
                normal = trial
                break
        if normal is None:
            raise ValueError("ring/surface atoms do not define a plane")
        z_axis = _unit(normal)
        x_axis = _unit(x_axis - np.dot(x_axis, z_axis) * z_axis)
    else:
        if site.frame_atom_indices:
            z_axis = _unit(
                center - np.mean(coordinates[list(site.frame_atom_indices)], axis=0)
            )
        else:
            others = [
                index for index in range(len(coordinates)) if index not in site.atom_indices
            ]
            if not others:
                raise ValueError("an atomic site needs frame atoms or a surrounding geometry")
            z_axis = _unit(center - np.mean(coordinates[others], axis=0))
        x_axis = _perpendicular_reference(coordinates, center, z_axis, site)
    y_axis = _unit(np.cross(z_axis, x_axis))
    x_axis = _unit(np.cross(y_axis, z_axis))
    return center, x_axis, y_axis, z_axis


def _perpendicular_reference(
    coordinates: np.ndarray,
    center: np.ndarray,
    axis: np.ndarray,
    site: InteractionOrientationSite,
) -> np.ndarray:
    surrounding = tuple(
        index for index in range(len(coordinates)) if index not in site.atom_indices
    )
    candidate_sets = (
        (site.frame_atom_indices, surrounding)
        if site.frame_atom_indices
        else (surrounding,)
    )
    for candidates in candidate_sets:
        ranked = []
        for index in candidates:
            vector = coordinates[index] - center
            perpendicular = vector - np.dot(vector, axis) * axis
            norm = float(np.linalg.norm(perpendicular))
            if norm > _TOLERANCE:
                ranked.append(
                    (float(np.linalg.norm(vector)), int(index), perpendicular)
                )
        if ranked:
            _distance, _index, vector = min(
                ranked, key=lambda item: (item[0], item[1])
            )
            return _unit(vector)
    raise ValueError("interaction site does not define a non-collinear local frame")


def _stratum_direction(
    site: InteractionOrientationSite,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    z_axis: np.ndarray,
    *,
    face: int,
    polar: int,
    azimuth: int,
) -> np.ndarray:
    angle = 2.0 * pi * (azimuth + 0.5) / site.azimuth_sectors
    radial = cos(angle) * x_axis + sin(angle) * y_axis
    kind = site.normalized_kind
    if kind == "pi-bond":
        # Preserve the two physically distinct faces of a pi site.  Without
        # the face sign, syn/anti-like approaches collapse into one basin.
        axial_fraction = (
            float(face) * (polar + 0.5) / site.polar_sectors
            if face in {-1, 1}
            else 0.0
        )
        return _unit(radial + 0.6 * axial_fraction * z_axis)
    if kind in {"ring", "surface"}:
        tilt = (polar + 1.0) / (site.polar_sectors + 1.0) * (pi / 3.0)
        return _unit(face * cos(tilt) * z_axis + sin(tilt) * radial)
    polar_angle = (polar + 0.5) * pi / site.polar_sectors
    return _unit(cos(polar_angle) * z_axis + sin(polar_angle) * radial)


def _direction_accessibility(
    coordinates: np.ndarray,
    center: np.ndarray,
    direction: np.ndarray,
    site: InteractionOrientationSite,
    radii: np.ndarray,
    probe_radius: float,
) -> float:
    probe = center + site.approach_distance_angstrom * direction
    excluded = set(site.atom_indices)
    margins = [
        float(np.linalg.norm(probe - coordinate) - radii[index] - probe_radius)
        for index, coordinate in enumerate(coordinates)
        if index not in excluded
    ]
    if not margins:
        return 1.0
    minimum_margin = min(margins)
    return float(np.clip(0.5 + 0.5 * minimum_margin, 0.0, 1.0))


def _canonical_azimuth(site: InteractionOrientationSite, azimuth: int) -> int:
    distinct = site.azimuth_sectors // site.azimuth_symmetry_number
    return int(azimuth) % distinct


def _basin_label(
    site: InteractionOrientationSite,
    face: int,
    polar: int,
    azimuth: int,
) -> str:
    face_label = (
        "F"
        if site.equivalent_faces or face == 0
        else "P"
        if face > 0
        else "M"
    )
    return f"{face_label}-p{int(polar):02d}-a{_canonical_azimuth(site, azimuth):02d}"


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= _TOLERANCE:
        raise ValueError("cannot construct a local frame from a zero vector")
    return np.asarray(vector, dtype=float) / norm


def _axis_angle_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    unit = _unit(axis)
    skew = np.asarray(
        (
            (0.0, -unit[2], unit[1]),
            (unit[2], 0.0, -unit[0]),
            (-unit[1], unit[0], 0.0),
        )
    )
    return (
        np.eye(3)
        + sin(angle) * skew
        + (1.0 - cos(angle)) * (skew @ skew)
    )


def _axis_rotation(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    left = _unit(source)
    right = _unit(target)
    cross = np.cross(left, right)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.clip(np.dot(left, right), -1.0, 1.0))
    if sine <= _TOLERANCE:
        if cosine > 0.0:
            return np.eye(3)
        trial = np.asarray((1.0, 0.0, 0.0))
        if abs(left[0]) > 0.8:
            trial = np.asarray((0.0, 1.0, 0.0))
        return _axis_angle_rotation(np.cross(left, trial), pi)
    axis = cross / sine
    return _axis_angle_rotation(axis, atan2(sine, cosine))
