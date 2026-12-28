"""Qualify bound radial spectra with the existing sine DVR; no source evaluations."""

from pathlib import Path
import subprocess, sys, json, numpy as np, hashlib
from scipy.linalg import eigh
from scipy.special import logsumexp

assert (
    subprocess.check_output(["scutil", "--get", "ComputerName"], text=True).strip()
    == "Mac Studio di Vincenzo"
)
root = Path(__file__).resolve().parents[2]
job = root / "molecular"
folder = job / "output/master_equation/soft_motions"
for pool in (job / "coordinate_owner/packages", root / "packages"):
    for path in sorted(pool.glob("*/src")):
        sys.path.insert(0, str(path))
import matrix_zaff

matrix_zaff.__path__.insert(0, str(root / "packages/matrix-zaff/src/matrix_zaff"))
from matrix_zaff.radial import ContactCapturePotential
from matrix_dvr.sine_galerkin import sine_product_quadrature

fits = json.loads((folder / "fit_qualification.json").read_text())
row = fits["profiles"][0]
assert row["qualified"]
model = ContactCapturePotential.from_dict(row["model"])
sample = json.loads((folder / "samples.json").read_text())["profiles"][0]
mass = sample["effective_mass_or_inertia_amu_A2"]
temperatures = np.array([200.0, 250.0, 298.0, 350.0, 400.0, 500.0, 600.0])
spectra = []
records = []
for lower, upper, basis in (
    (model.minimum_radius, 24.0, 384),
    (model.minimum_radius, 24.0, 512),
    (model.minimum_radius, 32.0, 640),
    (model.minimum_radius + 0.02, 24.0, 512),
):
    rule = sine_product_quadrature([[lower, upper]], [basis], [2 * basis + 31])
    x = rule["points"][:, 0]
    v = np.array([model.derivatives(float(r)).energy for r in x])
    values = rule["values"]
    derivative = (1j * rule["momenta"][:, 0]).real
    H = 16.857629206 / mass * (derivative.T @ derivative) + values.T @ (v[:, None] * values)
    levels = eigh(H, eigvals_only=True, subset_by_value=(-np.inf, model.asymptote))
    spectra.append(levels)
    logQ = logsumexp(-1.4387768775039338 / temperatures[:, None] * levels, axis=1)
    records.append(
        dict(
            lower_A=lower,
            upper_A=upper,
            basis=basis,
            bound_levels_cm=levels.tolist(),
            bound_state_count=len(levels),
            log_partition=logQ.tolist(),
        )
    )
    print(
        "radial spectrum",
        lower,
        upper,
        basis,
        "count",
        len(levels),
        "first",
        levels[:4],
        flush=True,
    )
ref = spectra[1]
checks = []
for i in (0, 2, 3):
    other = spectra[i]
    same = len(other) == len(ref)
    error = float(max(abs(other - ref))) if same else None
    thermal = float(
        max(abs(np.expm1(np.array(records[i]["log_partition"]) - records[1]["log_partition"])))
    )
    checks.append(
        dict(
            comparison=i,
            bound_count_equal=same,
            maximum_bound_level_difference_cm=error,
            partition_max_relative_change=thermal,
        )
    )
    print("radial check", checks[-1], flush=True)
qualified = all(
    c["bound_count_equal"]
    and c["maximum_bound_level_difference_cm"] < (10.0 if c["comparison"] == 3 else 0.1)
    and c["partition_max_relative_change"] < 0.01
    for c in checks
)
report = dict(
    qualified=qualified,
    tolerances=dict(
        numerical_bound_level_cm=0.1, inner_wall_sensitivity_cm=10.0, partition_relative=0.01
    ),
    schema="matrix.master_equation.radial_bound_DVR.v1",
    host="Mac Studio di Vincenzo",
    runs=records,
    checks=checks,
    new_source_evaluations=0,
    kinetic_model="constant reference projected mass, reduced J=0 radial wave, Dirichlet walls",
    qualification_scope="bound spectrum on acquired inner domain; rotational coupling and complete molecular DOS not certified",
    implementation_sha256={
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (
            Path(__file__),
            root / "packages/matrix-dvr/src/matrix_dvr/sine_galerkin.py",
            root / "packages/matrix-zaff/src/matrix_zaff/radial.py",
        )
    },
    fit_sha256=hashlib.sha256((folder / "fit_qualification.json").read_bytes()).hexdigest(),
)
(folder / "radial_DVR_qualification.json").write_text(json.dumps(report, indent=2) + "\n")
np.savez_compressed(
    folder / "fragment_separation_DVR.npz",
    levels_cm=ref,
    weights=np.ones(len(ref)),
    temperatures_K=temperatures,
    log_partition=np.array(records[1]["log_partition"]),
)

print("RADIAL BOUND DVR QUALIFIED", qualified, flush=True)

angular = json.loads((folder / "DVR_qualification.json").read_text())
if angular["source_fit_sha256"] != report["fit_sha256"]:
    raise ValueError("angular and radial certificates must refer to the same frozen fits")
qualified_names = [r["name"] for r in angular["profiles"] if r["qualified"]]
if qualified:
    qualified_names.append("fragment_separation")
completion = dict(
    schema="matrix.master_equation.soft_motion_completion.v1",
    host="Mac Studio di Vincenzo",
    qualified=len(set(qualified_names)) == 4 and fits["qualified"],
    qualified_profile_names=qualified_names,
    required_profile_count=4,
    fit_sha256=report["fit_sha256"],
    angular_DVR_certificate_sha256=hashlib.sha256(
        (folder / "DVR_qualification.json").read_bytes()
    ).hexdigest(),
    radial_DVR_certificate_sha256=hashlib.sha256(
        (folder / "radial_DVR_qualification.json").read_bytes()
    ).hexdigest(),
    new_source_evaluations=0,
    new_electronic_jobs=0,
    scope="four diagonal local Hamiltonians with reference masses/inertias; radial bound states only",
    complete_density_of_states_qualified=False,
    polar_completion_sha256=angular.get('polar_completion_sha256'),
)
(folder / "soft_motion_completion.json").write_text(json.dumps(completion, indent=2) + "\n")
