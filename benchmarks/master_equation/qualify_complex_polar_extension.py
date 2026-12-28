"""Validate the current polar function against both fixed checking angles."""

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
    for source in sorted((root / "packages").glob("*/src")):
        sys.path.insert(0, str(source))
    import numpy as np
    from matrix_dvr.rational_periodic_eg import PositiveStiffnessPeriodicEG

    job = root / "molecular"
    original = job / "output/master_equation/soft_motions"
    folder = original.parent / "polar_two_node_refinement"
    plan_path = folder / "plan.json"
    plan = json.loads(plan_path.read_text())
    approval = json.loads((folder / "approval.json").read_text())
    if not approval["approved"] or approval["plan_sha256"] != digest(plan_path):
        raise ValueError("approval bound to the fixed two-node plan required")
    old = json.loads((original / "samples.json").read_text())
    identity = old["source_identity"]
    for oldkey, newkey in (("scalar_source_sha256", "scalar_source_sha256"),
                           ("library_sha256", "library_sha256"),
                           ("reference_hessian_sha256", "reference_geometry_sha256"),
                           ("reference_energy_sha256", "reference_energy_sha256")):
        if identity[oldkey] != plan[newkey]:
            raise ValueError("source or reference differs between original and new observations")
    for file, key in ((job / "runtime/energy.dylib", "library_sha256"),
                      (job / "runtime/CH5O2_VBMM_2023.checked.f", "scalar_source_sha256"),
                      (job / "input/RC_hessian.npz", "reference_geometry_sha256"),
                      (job / "input/RC.json", "reference_energy_sha256")):
        if digest(file) != plan[key]:
            raise ValueError("current source/reference differs from acquired samples")
    acquired = json.loads((folder / "samples.json").read_text())
    if acquired["acquired_new_geometries"] != 2 or len(list((folder / "scalar_packets").glob("*.json"))) != 2:
        raise ValueError("exactly the two approved observations must be present")
    row = acquired["profiles"][0]
    angles = np.array(row["coordinates"])
    energy = np.array(row["energies_cm"])
    checking = np.zeros(len(angles), bool)
    checking[row["validation_indices"]] = True
    if angles[checking].tolist() != [210., 240.]:
        raise ValueError("checking angles must remain 210 and 240 degrees")
    fit_path = original / "fit_qualification.json"
    fit = next(r for r in json.loads(fit_path.read_text())["profiles"]
               if r["name"] == "fragment_COM_polar")
    model = PositiveStiffnessPeriodicEG.from_dict(fit["model"])
    prediction = model.evaluate(np.deg2rad(angles))
    error = prediction - energy
    check_error = float(max(abs(error[checking])))
    fit_error = float(max(abs(error[~checking])))
    passed = check_error <= 5. and fit_error <= 5.
    report = dict(
        schema="matrix.master_equation.polar_extended_validation.v1",
        host=host,
        qualified=passed,
        status="fit_validated" if passed else "fit_not_qualified",
        tolerance_cm=5.,
        checking_angles_degree=angles[checking].tolist(),
        checking_errors_cm=error[checking].tolist(),
        checking_max_error_cm=check_error,
        revised_training_max_error_cm=fit_error,
        angles_degree=angles.tolist(),
        energies_cm=energy.tolist(),
        predictions_cm=prediction.tolist(),
        errors_cm=error.tolist(),
        validated_fit_sha256=digest(fit_path),
        sample_sha256=digest(folder / "samples.json"),
        plan_sha256=digest(plan_path),
        driver_sha256=digest(__file__),
        source_identity_consistent=True,
        new_source_evaluations=0,
        new_electronic_jobs=0,
        acquisition_budget_exhausted=True,
        previous_one_check_certificate_sufficient_for_extended_plan=False,
        complete_density_of_states_qualified=False,
    )
    (folder / "qualification.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
