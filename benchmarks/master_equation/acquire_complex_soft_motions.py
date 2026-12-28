"""Acquire exactly the approved fixed scalar-PES nodes; no derivative stencils.

Reference gradients/Hessians are reused. The scalar potential is evaluated only
at new declared geometries, never at dense DVR nodes or numerical midpoints.
"""

from pathlib import Path
import hashlib
import json
import subprocess
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    host = subprocess.check_output(["scutil", "--get", "ComputerName"], text=True).strip()
    if host != "Mac Studio di Vincenzo":
        raise SystemExit("verified Mac Studio required")
    root = Path(__file__).resolve().parents[2]
    job = root / "molecular"
    for pool in (job / "coordinate_owner/packages", root / "packages"):
        for path in sorted(pool.glob("*/src")):
            sys.path.insert(0, str(path))
    sys.path.insert(0, str(job / "runtime"))
    import numpy as np
    from scipy.spatial.transform import Rotation
    from qualify_oh_ch3oh_stationary import Surface, MASS
    from matrix_dvr.analytic_fit_policy import validate_sample_plan, POLICY_ID, POLICY_SHA256
    from matrix_smith.eckart_chart import eckart_rigid_constraint_rows

    folder = job / "output/master_equation/soft_motions"
    folder.mkdir(parents=True, exist_ok=True)
    plan_path = job / "output/master_equation/soft_motion_plan.json"
    plan = json.loads(plan_path.read_text())
    approval = json.loads((folder / "approval.json").read_text())
    if approval.get("approved") is not True or approval["plan_sha256"] != sha(plan_path):
        raise ValueError("explicit approval bound to the frozen plan required")
    if plan["source_geometry_sha256"] != sha(job / "input/RC_hessian.npz"):
        raise ValueError("plan geometry changed")
    validate_sample_plan(sample_count=20, sample_budget=plan["maximum_nominal_nodes"])
    identity = dict(
        plan_sha256=sha(plan_path),
        driver_sha256=sha(__file__),
        scalar_source_sha256=sha(job / "runtime/CH5O2_VBMM_2023.checked.f"),
        library_sha256=sha(job / "runtime/energy.dylib"),
        reference_hessian_sha256=sha(job / "input/RC_hessian.npz"),
        reference_energy_sha256=sha(job / "input/RC.json"),
    )
    path = folder / "identity.json"
    if path.exists() and json.loads(path.read_text()) != identity:
        raise ValueError("checkpoint source changed; previous acquisition preserved")
    path.write_text(json.dumps(identity, indent=2) + "\n")
    packet = np.load(job / "input/RC_hessian.npz")
    x = packet["xyz_A"]
    g = packet["gradient_hartree_per_A"]
    h = packet["hessian_hartree_per_A2"]
    reference = json.loads((job / "input/RC.json").read_text())["energy_hartree"]
    cm = 219474.6313705
    center = np.average(x[6:], axis=0, weights=MASS[6:])
    rigid = eckart_rigid_constraint_rows(x, MASS)
    weights = np.repeat(MASS, 3)
    mr = rigid.T / weights[:, None]
    pes = Surface(job / "runtime/energy.dylib")
    cache = folder / "scalar_packets"
    cache.mkdir(exist_ok=True)
    rows = []
    for profile in plan["profiles"]:
        name = profile["name"]
        points = profile.get("coordinates_A", profile.get("angles_degree"))
        geometries = []
        velocity = np.zeros_like(x)
        acceleration = np.zeros_like(x)
        if name == "fragment_separation":
            axis = np.array(profile["direction"])
            r0 = float(np.linalg.norm(center - np.array(profile["origin_A"])))
            velocity[6:] = axis
            for i, radius in enumerate(points):
                y = x.copy()
                y[6:] += (radius - r0) * axis
                if i == profile["reference_node_index"]:
                    y = x.copy()
                geometries.append(y)
        else:
            axis = np.array(profile["axis"])
            pivot = np.array(profile["pivot_A"])
            if name.startswith("fragment_COM"):
                delta = center - pivot
                velocity[6:] = np.cross(axis, delta)
                acceleration[6:] = np.cross(axis, velocity[6])
            else:
                velocity[6:] = np.cross(axis, x[6:] - pivot)
                acceleration[6:] = np.cross(axis, velocity[6:])
            for angle in points:
                rotate = Rotation.from_rotvec(axis * np.deg2rad(angle))
                y = x.copy()
                if name.startswith("fragment_COM"):
                    y[6:] += rotate.apply(center - pivot) - (center - pivot)
                else:
                    y[6:] = pivot + rotate.apply(x[6:] - pivot)
                if angle == 0.0:
                    y = x.copy()
                geometries.append(y)
        energies = []
        for i, y in enumerate(geometries):
            path = cache / (hashlib.sha256(y.tobytes()).hexdigest() + ".json")
            if path.exists():
                energy = json.loads(path.read_text())["energy_hartree"]
            elif np.array_equal(y, x):
                energy = reference
            else:
                if len(list(cache.glob("*.json"))) >= plan["maximum_new_reference_geometries"]:
                    raise RuntimeError("approved scalar-node budget exhausted")
                energy = pes(y)
                path.write_text(json.dumps(dict(energy_hartree=energy, xyz_A=y.tolist())) + "\n")
            energies.append((energy - reference) * cm)
        v = velocity.ravel()
        a = acceleration.ravel()
        projected = v - mr @ np.linalg.solve(rigid @ mr, rigid @ v)
        rows.append(
            dict(
                name=name,
                coordinates=points,
                energies_cm=energies,
                validation_indices=profile["validation_indices"],
                reference_gradient_cm=float(g @ v * cm),
                reference_curvature_cm=float((v @ h @ v + g @ a) * cm),
                effective_mass_or_inertia_amu_A2=float(projected @ (weights * projected)),
                reference_derivatives_source="existing Cartesian gradient and Hessian; exact path chain rule",
                coordinates_unit="Angstrom" if name == "fragment_separation" else "degree",
            )
        )
        print(name, "energies cm-1", energies, flush=True)
    report = dict(
        schema="matrix.master_equation.complex_soft_motion_samples.v1",
        host=host,
        nominal_nodes=20,
        new_scalar_PES_calls=pes.calls,
        acquired_new_geometries=len(list(cache.glob("*.json"))),
        source_identity=identity,
        new_electronic_jobs=0,
        new_Hessians=0,
        new_derivative_stencil_nodes=0,
        protocol_id=POLICY_ID,
        policy_sha256=POLICY_SHA256,
        profiles=rows,
    )
    (folder / "samples.json").write_text(json.dumps(report, indent=2) + "\n")
    print("ACQUISITION COMPLETE", report["acquired_new_geometries"], "new geometries", flush=True)


if __name__ == "__main__":
    main()
