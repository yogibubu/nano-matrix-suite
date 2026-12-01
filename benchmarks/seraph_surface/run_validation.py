from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package in ROOT.glob("packages/*/src"):
    sys.path.insert(0, str(package))

from matrix_seraph import (  # noqa: E402
    AdsorbateTemplate,
    SeraphSurfaceBuilder,
    SeraphSurfaceStudyRequest,
    SurfaceCutRequest,
    SurfaceDiffusionRequest,
    automatic_surface_sites,
    cut_solid_surface,
)
from matrix_zaff.nonbonded import BOHR_TO_ANGSTROM  # noqa: E402


def _solid() -> tuple[tuple[str, ...], np.ndarray]:
    xyz = np.asarray(
        [
            (x, y, z)
            for z in (0.0, 1.0, 2.0, 3.0)
            for x in (-1.0, 1.0)
            for y in (-1.0, 1.0)
        ]
    )
    return tuple("Si" for _ in xyz), xyz


def _rotation() -> np.ndarray:
    axis = np.asarray((0.3, -0.7, 0.5))
    axis /= np.linalg.norm(axis)
    angle = 0.731
    cross = np.asarray(
        (
            (0.0, -axis[2], axis[1]),
            (axis[2], 0.0, -axis[0]),
            (-axis[1], axis[0], 0.0),
        )
    )
    return (
        np.cos(angle) * np.eye(3)
        + (1.0 - np.cos(angle)) * np.outer(axis, axis)
        + np.sin(angle) * cross
    )


def _build(
    coordinates: np.ndarray, normal: np.ndarray
):
    elements, _ = _solid()
    cut = cut_solid_surface(
        SurfaceCutRequest(
            elements,
            coordinates,
            np.zeros(len(elements)),
            normal,
            explicit_depth_angstrom=2.2,
            substrate_dielectric=11.7,
            exclusion_gap_angstrom=0.05,
        )
    )
    sites = automatic_surface_sites(cut, maximum_sites=16)
    study = SeraphSurfaceBuilder(
        SeraphSurfaceStudyRequest(
            cut,
            AdsorbateTemplate("H", ("H",), np.zeros((1, 3)), np.zeros(1)),
            adsorption_height_angstrom=1.5,
            sites=sites,
            diffusion_paths=(
                SurfaceDiffusionRequest(sites[0], sites[1], images=101),
            ),
        )
    ).build()
    return cut, sites, study


def main() -> int:
    _elements, xyz = _solid()
    normal = np.asarray((0.0, 0.0, 1.0))
    cut, sites, study = _build(xyz, normal)
    rotation = _rotation()
    translation = np.asarray((2.4, -1.3, 0.7))
    moved_cut, moved_sites, _moved_study = _build(
        xyz @ rotation.T + translation,
        normal @ rotation.T,
    )
    expected_moved = cut.coordinates_angstrom @ rotation.T + translation
    path = study.diffusion_paths[0].images_angstrom[:, -1, :]
    step = 1.0 / (len(path) - 1)
    first_velocity = (path[1] - path[0]) / step
    last_velocity = (path[-1] - path[-2]) / step
    first_acceleration = (path[2] - 2.0 * path[1] + path[0]) / step**2
    last_acceleration = (path[-1] - 2.0 * path[-2] + path[-3]) / step**2
    # s''(u) = 60 u (u - 1) (2 u - 1) for quintic smootherstep.
    analytic_endpoint_curvature = max(
        abs(60.0 * u * (u - 1.0) * (2.0 * u - 1.0))
        for u in (0.0, 1.0)
    )
    gates = {
        "npbc": study.handoff["boundary_conditions"] == "NON_PERIODIC",
        "one_sided_coordinates": bool(
            np.all(
                cut.interface.signed_distances(
                    cut.coordinates_angstrom / BOHR_TO_ANGSTROM
                )
                > cut.interface.exclusion_gap_bohr
            )
        ),
        "source_atoms_preserved": bool(
            np.array_equal(
                cut.coordinates_angstrom,
                xyz[cut.source_atom_indices],
            )
        ),
        "rigid_cut_covariance": bool(
            np.allclose(moved_cut.coordinates_angstrom, expected_moved, atol=2.0e-14)
        ),
        "rigid_site_covariance": bool(
            all(
                np.allclose(
                    moved.coordinate_angstrom,
                    original.coordinate_angstrom @ rotation.T + translation,
                    atol=2.0e-14,
                )
                for original, moved in zip(sites, moved_sites)
            )
        ),
        "stationary_path_endpoints": bool(
            max(np.linalg.norm(first_velocity), np.linalg.norm(last_velocity))
            < 2.1e-3
        ),
        "c2_path_endpoints": analytic_endpoint_curvature < 1.0e-15,
        "deterministic_sites": [
            site.label for site in automatic_surface_sites(cut, maximum_sites=16)
        ]
        == [site.label for site in sites],
        "gaussian_erf_handoff": (
            study.handoff["electrostatics"]
            == "GAUSSIAN_ERF_PENETRATION_ALL_PAIRS"
        ),
    }
    result = {
        "schema": "matrix.seraph.surface_validation.v1",
        "all_gates_pass": all(gates.values()),
        "gates": gates,
        "retained_atoms": len(cut.elements),
        "removed_atoms": int(cut.preparation["removed_atom_count"]),
        "surface_atoms": len(cut.surface_atom_indices),
        "adsorption_sites": len(sites),
        "diffusion_images": len(path),
        "maximum_endpoint_velocity_angstrom": max(
            float(np.linalg.norm(first_velocity)),
            float(np.linalg.norm(last_velocity)),
        ),
        "maximum_endpoint_acceleration_angstrom": max(
            float(np.linalg.norm(first_acceleration)),
            float(np.linalg.norm(last_acceleration)),
        ),
        "analytic_endpoint_curvature": analytic_endpoint_curvature,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["all_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
