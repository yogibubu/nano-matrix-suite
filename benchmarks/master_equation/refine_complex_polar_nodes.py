"""Acquire only the two explicitly approved polar geometries on Mac Studio."""

from pathlib import Path
import hashlib
import json
import subprocess
import sys


def digest(path):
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

    old = job / "output/master_equation/soft_motions"
    folder = old.parent / "polar_two_node_refinement"
    folder.mkdir(exist_ok=True)
    plan_path = job / "output/master_equation/soft_motion_plan.json"
    plan = dict(
        profile="fragment_COM_polar",
        new_angles_degree=[180., 240.],
        new_fit_angles_degree=[180.],
        checking_angles_degree=[210., 240.],
        maximum_new_source_evaluations=2,
        maximum_new_geometries=2,
        max_validation_error_cm=5.,
        old_plan_sha256=digest(plan_path),
        old_samples_sha256=digest(old / "samples.json"),
        reference_geometry_sha256=digest(job / "input/RC_hessian.npz"),
        reference_energy_sha256=digest(job / "input/RC.json"),
        scalar_source_sha256=digest(job / "runtime/CH5O2_VBMM_2023.checked.f"),
        library_sha256=digest(job / "runtime/energy.dylib"),
        policy_id=POLICY_ID,
        policy_sha256=POLICY_SHA256,
        adaptive_source_sampling=False,
        new_electronic_jobs=0,
        new_Hessians=0,
        relaxation_steps=0,
    )
    destination = folder / "plan.json"
    if destination.exists() and json.loads(destination.read_text()) != plan:
        raise ValueError("frozen two-node plan changed; preserve its observations")
    destination.write_text(json.dumps(plan, indent=2) + "\n")
    approval = dict(approved=True, user_instruction="Approvo i due punti",
                    approved_request="180 degrees for fit; 240 for validation; 210 remains excluded; maximum two scalar PES calls",
                    plan_sha256=digest(destination))
    approval_path = folder / "approval.json"
    if approval_path.exists() and json.loads(approval_path.read_text()) != approval:
        raise ValueError("existing approval identity changed")
    approval_path.write_text(json.dumps(approval, indent=2) + "\n")
    validate_sample_plan(sample_count=7, sample_budget=7)
    identity = dict(plan_sha256=digest(destination), driver_sha256=digest(__file__))
    identity_path = folder / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("acquisition driver changed; previous checkpoint preserved")
    identity_path.write_text(json.dumps(identity, indent=2) + "\n")
    original = json.loads((old / "samples.json").read_text())
    row = next(r for r in original["profiles"] if r["name"] == plan["profile"])
    profile = next(p for p in json.loads(plan_path.read_text())["profiles"] if p["name"] == plan["profile"])
    x = np.load(job / "input/RC_hessian.npz")["xyz_A"]
    center = np.average(x[6:], axis=0, weights=MASS[6:])
    delta = center - np.array(profile["pivot_A"])
    axis = np.array(profile["axis"])
    reference = json.loads((job / "input/RC.json").read_text())["energy_hartree"]
    cache = folder / "scalar_packets"
    cache.mkdir(exist_ok=True)
    pes = Surface(job / "runtime/energy.dylib")
    observations = dict(zip(row["coordinates"], row["energies_cm"]))
    for angle in plan["new_angles_degree"]:
        y = x.copy()
        y[6:] += Rotation.from_rotvec(axis*np.deg2rad(angle)).apply(delta)-delta
        path = cache / (hashlib.sha256(y.tobytes()).hexdigest()+".json")
        if path.exists():
            packet = json.loads(path.read_text())
            if packet["angle_degree"] != angle or packet["xyz_A"] != y.tolist():
                raise ValueError("cached geometry identity mismatch")
            energy = packet["energy_hartree"]
        else:
            if len(list(cache.glob('*.json'))) >= 2:
                raise ValueError("approved two-node budget exhausted")
            energy = pes(y)
            path.write_text(json.dumps(dict(angle_degree=angle, xyz_A=y.tolist(),
                                             energy_hartree=energy)) + "\n")
        observations[angle] = float((energy-reference)*219474.6313705)
        print("polar acquired", angle, observations[angle], "cm-1", flush=True)
    angles = sorted(observations)
    result = dict(row, coordinates=angles, energies_cm=[observations[a] for a in angles],
        validation_indices=[angles.index(a) for a in plan["checking_angles_degree"]])
    report = dict(host=host, plan_sha256=digest(destination), profiles=[result],
        new_source_evaluations_this_run=pes.calls, acquired_new_geometries=len(list(cache.glob('*.json'))),
        maximum_new_geometries=2, new_electronic_jobs=0, new_Hessians=0,
        original_samples_sha256=plan['old_samples_sha256'],
        protocol_id=POLICY_ID, policy_sha256=POLICY_SHA256)
    (folder / "samples.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
