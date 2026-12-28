"""Prepare, but never execute, a fixed entrance-complex DVR acquisition plan."""

from pathlib import Path
import hashlib
import json
import subprocess
import sys


def main():
    host = subprocess.check_output(["scutil", "--get", "ComputerName"], text=True).strip()
    if host != "Mac Studio di Vincenzo":
        raise SystemExit("verified Mac Studio required")
    root = Path(__file__).resolve().parents[2]
    job = root / "molecular"
    for path in sorted((job / "coordinate_owner/packages").glob("*/src")):
        sys.path.insert(0, str(path))
    sys.path.insert(0, str(job / "runtime"))
    import numpy as np
    from oh_ch3oh_periodic_geometry import rotor_axis, velocity
    from qualify_oh_ch3oh_stationary import MASS

    x = np.load(job / "input/RC_hessian.npz")["xyz_A"]
    centers = [
        np.average(x[part], axis=0, weights=MASS[part]) for part in (slice(0, 6), slice(6, 8))
    ]
    direction = centers[1] - centers[0]
    radius = float(np.linalg.norm(direction))
    direction /= radius
    co = x[1] - x[0]
    co /= np.linalg.norm(co)
    polar = np.cross(co, direction)
    polar /= np.linalg.norm(polar)
    existing = [
        json.loads((job / "input" / name).read_text())["rotor"]
        for name in ("RC_CO_profile_definition.json", "RC_OH_profile_definition.json")
    ]
    ohbond = x[7] - x[6]
    ohbond /= np.linalg.norm(ohbond)
    second_oh = np.cross(ohbond, rotor_axis(x, existing[1]))
    second_oh /= np.linalg.norm(second_oh)

    def translation_rotation(axis):
        v = np.zeros_like(x)
        v[6:] = np.cross(axis, direction * radius)
        return v.ravel()

    radial = np.zeros_like(x)
    radial[6:] = direction
    tilt = np.zeros_like(x)
    tilt[6:] = np.cross(second_oh, x[6:] - centers[1])
    vectors = np.column_stack(
        [
            *(velocity(x, s) for s in existing),
            radial.ravel(),
            translation_rotation(co),
            translation_rotation(polar),
            tilt.ravel(),
        ]
    )
    # Test independence after removing total translation and rotation.
    from matrix_smith.eckart_chart import eckart_rigid_constraint_rows

    constraints = eckart_rigid_constraint_rows(x, MASS)
    weights = np.repeat(MASS, 3)
    mr = constraints.T / weights[:, None]
    vectors -= mr @ np.linalg.solve(constraints @ mr, constraints @ vectors)
    singular = np.linalg.svd(np.sqrt(weights[:, None]) * vectors, compute_uv=False)
    if min(singular) < 1e-7:
        raise ValueError("proposed local motions are dependent at the reference geometry")
    maximum = max(8.0, 1.6 * radius)
    minimum = (2 * radius**-6 - maximum**-6) ** (-1 / 6)
    radii = np.linspace(minimum**-6, maximum**-6, 5) ** (-1 / 6)
    angles = [0.0, 60.0, 150.0, 210.0, 300.0]
    profiles = [
        dict(
            name="fragment_separation",
            coordinates_A=radii.tolist(),
            validation_indices=[2],
            direction=direction.tolist(),
            analytic_family="ZAFF inverse-distance form with physical long-range prior",
            origin_A=centers[0].tolist(),
            reference_node_index=2,
            spectrum="bound radial levels; continuum belongs to the capture flux",
        ),
        dict(
            name="fragment_COM_azimuth",
            angles_degree=angles,
            validation_indices=[3],
            axis=co.tolist(),
            pivot_A=centers[0].tolist(),
            analytic_family="periodic Fourier",
        ),
        dict(
            name="fragment_COM_polar",
            angles_degree=angles,
            validation_indices=[3],
            axis=polar.tolist(),
            pivot_A=centers[0].tolist(),
            analytic_family="periodic Fourier",
        ),
        dict(
            name="second_OH_tilt",
            angles_degree=angles,
            validation_indices=[3],
            axis=second_oh.tolist(),
            pivot_A=centers[1].tolist(),
            analytic_family="periodic Fourier",
        ),
    ]
    result = dict(
        schema="matrix.master_equation.complex_soft_motion_plan.v1",
        approved=False,
        execution_launched=False,
        host=host,
        source="existing original analytic PES; no electronic backend",
        source_geometry_sha256=hashlib.sha256(
            (job / "input/RC_hessian.npz").read_bytes()
        ).hexdigest(),
        maximum_nominal_nodes=20,
        maximum_new_reference_geometries=16,
        existing_center_reused=True,
        new_electronic_jobs=0,
        new_Hessians=0,
        local_motion_singular_values=singular.tolist(),
        profiles=profiles,
        held_out_error_limit_cm=10.0,
        dense_DVR_evaluations="fitted analytic functions only",
        adaptive_source_sampling=False,
        automatic_budget_extension=False,
        qualification="fit, kinetic metric and spectrum must pass before any molecular rate is released",
    )
    folder = job / "output/master_equation"
    folder.mkdir(exist_ok=True)
    (folder / "soft_motion_plan.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
