"""Reproducible qualification of the automatic physical inverse workflow."""

from pathlib import Path
import os
import tempfile, json, hashlib, argparse
from copy import deepcopy
import numpy as np
from matrix_rovib import solve_lam_rotation
from matrix_rovib.structure_spectrum import fit_structure_pes_spectra
from matrix_rovib.physical_producer import (
    cartesian_lam_surface_response,
    build_physical_lam_producer,
)
from matrix_rovib.lam_surface_response import native_surface_response
from matrix_rovib import cartesian_lam_surface

root = Path(__file__).resolve().parents[3]


def chart(scale=0.0, pes=1.0, masses=None):
    q = np.arange(9) * 2 * np.pi / 9
    x = np.broadcast_to(
        np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 1.1, 0.2], [0.5, 0.5, 1.0]]), (9, 4, 3)
    ).copy()
    x[:, 3, 0] += 0.25 * np.cos(q)
    x[:, 3, 2] += 0.25 * np.sin(q)
    t = np.zeros((9, 4, 3, 1))
    t[:, 3, 0, 0] = -0.25 * np.sin(q)
    t[:, 3, 2, 0] = 0.25 * np.cos(q)
    return cartesian_lam_surface(
        (q,),
        (1 + scale) * x,
        (1 + scale) * t,
        [12.0, 16.0, 14.0, 1.0] if masses is None else masses,
        pes * 30000 * (1 - np.cos(q)),
        periodic=(True,),
    )


def reference_problem():
    from matrix_rovib import LAMRotationSurface, solve_lam_rotation

    q = np.arange(9) * (2 * np.pi / 9)
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=20 * (1 - np.cos(q)),
        F_MHz=np.full((9, 1, 1), 100.0),
        rho=np.zeros((9, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([1000.0, 700.0, 500.0]), (9, 3, 3)),
        periodic=(True,),
    )
    truth = solve_lam_rotation(surface, j_values=(0, 1), lam_state_count=3)
    observations = [
        dict(
            label=str(k),
            frequency_MHz=float(truth.blocks[1].energies_MHz[k] - truth.blocks[0].energies_MHz[0]),
            uncertainty_MHz=0.01,
            lower=dict(J=0, reference_index=0),
            upper=dict(J=1, reference_index=k),
        )
        for k in (3, 6)
    ]
    request = dict(
        schema="matrix.lock.lam_spectral_fit.v1",
        lam_states=3,
        variables=[dict(path="R.offset.0.0", initial=5.0, scale=10.0)],
        observations=observations,
        options=dict(jacobian_scheme="analytic", convergence=dict(mode="statistical")),
    )
    return surface, request


class Producer:
    def __call__(self, p):
        return dict(native=chart(p["length"], p["barrier"]))

    def derivatives(self, p):
        s = self(p)["native"]
        factor = -2 / (1 + p["length"])
        return dict(
            native=dict(
                length=dict(
                    F_MHz=factor * s.F_MHz,
                    R_MHz=factor * s.R_MHz,
                    geometric_potential_MHz=factor * s.geometric_potential_MHz,
                ),
                barrier=dict(potential_MHz=s.potential_MHz / p["barrier"]),
            )
        )


producer = Producer()
truth = producer(dict(length=0.004, barrier=1.02))["native"]
solved = solve_lam_rotation(truth, j_values=(0, 1), lam_state_count=9)
obs = [
    dict(
        lower=dict(J=0, reference_index=0),
        upper=dict(J=1, reference_index=k),
        frequency_MHz=float(solved.blocks[1].energies_MHz[k] - solved.blocks[0].energies_MHz[0]),
        uncertainty_MHz=0.1,
    )
    for k in (0, 1, 2, 3, 4, 7, 13)
]
local = dict(schema="matrix.lock.lam_spectral_fit.v1", lam_states=9, variables=[], observations=obs)
request = dict(
    schema="matrix.lock.structure_pes_fit.v1",
    datasets=[dict(system="native", request=local)],
    variables=[
        dict(name="length", kind="structure", initial=0.0, scale=0.01, lower=-0.05, upper=0.05),
        dict(name="barrier", kind="pes", initial=1.0, scale=0.1, lower=0.5, upper=1.5),
    ],
    options=dict(max_nfev=30),
)
result = fit_structure_pes_spectra(producer, request)
assert result["success"], result
np.testing.assert_allclose([v["value"] for v in result["variables"]], [0.004, 1.02], atol=2.0e-7)
q = np.arange(9) * 2 * np.pi / 9
x = np.broadcast_to(
    np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 1.1, 0.2], [0.5, 0.5, 1.0]]), (9, 4, 3)
).copy()
x[:, 3, 0] += 0.25 * np.cos(q)
x[:, 3, 2] += 0.25 * np.sin(q)
t = np.zeros((9, 4, 3, 1))
t[:, 3, 0, 0] = -0.25 * np.sin(q)
t[:, 3, 2, 0] = 0.25 * np.cos(q)
surface, ds = cartesian_lam_surface_response(
    (q,),
    x,
    t,
    [12.0, 16.0, 14.0, 1.0],
    30000 * (1 - np.cos(q)),
    x[None],
    t[None],
    np.zeros((1, 9)),
    periodic=(True,),
)
for name in ("F_MHz", "R_MHz", "geometric_potential_MHz"):
    np.testing.assert_allclose(ds[0][name], -2 * getattr(surface, name), rtol=1.0e-10, atol=1.0e-7)
from matrix_smith import (
    write_sonic_build_sections_from_cartesian,
    build_eckart_constrained_gic_chart,
)

with tempfile.TemporaryDirectory() as temp:
    definition = write_sonic_build_sections_from_cartesian(
        root / "data/lcb26/geometries/PCS2/acetic_acid.xyz",
        Path(temp) / "chart.xyzin",
        source_kind="xyz",
        symmetrize=True,
    )
    chartobj = build_eckart_constrained_gic_chart(
        definition,
        np.asarray(definition.reference_coordinates_angstrom),
        np.array([12.0, 12.0, 1.0, 1.0, 1.0, 16.0, 16.0, 1.0]),
        tolerance=1.0e-13,
    )
    lam = np.zeros((definition.rank, 1))
    lam[-1] = 1
    struct = np.zeros(definition.rank)
    struct[0] = 1
    spec = dict(
        schema="matrix.lock.physical_producer.v1",
        systems=[
            dict(
                name="a",
                chart=chartobj,
                coordinates=[np.linspace(-0.01, 0.01, 5).tolist()],
                periodic=[False],
                lam_gic_map=lam.tolist(),
                structure_gic_maps=dict(bond=struct.tolist()),
                potential=dict(
                    representation="terms",
                    terms=[dict(parameter="curvature", factors=[dict(function="power", order=2)])],
                ),
            )
        ],
    )
    configured = build_physical_lam_producer(spec)
    values = dict(bond=0.001, curvature=1.0e7)
    s = configured(values)["a"]
    der = configured.derivatives(values)["a"]
    h = 1.0e-4
    for name in ("F_MHz", "rho", "R_MHz", "geometric_potential_MHz"):
        plus = configured(dict(values, bond=values["bond"] + h))["a"]
        minus = configured(dict(values, bond=values["bond"] - h))["a"]
        numerical = (getattr(plus, name) - getattr(minus, name)) / (2 * h)
        np.testing.assert_allclose(der["bond"][name], numerical, rtol=2.0e-4, atol=0.3)
baseline_request = deepcopy(request)
baseline_request["options"]["jacobian"] = "numerical"
baseline = fit_structure_pes_spectra(producer, baseline_request)
assert baseline["success"]
assert result["producer_evaluations"] < baseline["producer_evaluations"]
resumed = fit_structure_pes_spectra(producer, result["restart_request"])
assert resumed["success"]
np.testing.assert_allclose(
    [row["calculated_MHz"] for row in resumed["comparisons"]],
    [row["calculated_MHz"] for row in result["comparisons"]],
    rtol=0.0,
    atol=1.0e-6,
)
assert resumed["optimizer_state"]["parameter_names"] == ["length", "barrier"]
point1 = dict(
    fitted_values=[v["value"] for v in result["variables"]],
    producer_evaluations=result["producer_evaluations"],
    numerical_reference_evaluations=baseline["producer_evaluations"],
    derivative_check=result["derivative_qualification"],
    restart_assignments_verified=True,
    metric_scaling_verified=True,
    smith_sparse_AD2_verified=True,
)
serialized = configured.to_specification()
reloaded = build_physical_lam_producer(serialized)
for field in ("potential_MHz", "F_MHz", "rho", "R_MHz", "geometric_potential_MHz"):
    np.testing.assert_array_equal(
        getattr(configured(values)["a"], field), getattr(reloaded(values)["a"], field)
    )
from matrix_rovib.physical_producer import trinity_qff_potential, evaluate_physical_potential

raw = dict(
    schema="matrix.trinity.normal_mode_qff.v1",
    normal_coordinate_convention="DIMENSIONLESS_HARMONIC_OSCILLATOR",
    cartesian_displacement_bohr_per_dimensionless=[[1.0], [0.0], [0.0]],
    **{
        "harmonic_frequencies_cm-1": [100.0],
        "cubic_terms": [{"indices_zero_based": [0, 0, 0], "value_cm-1": 12.0}],
        "semidiagonal_quartic_terms": [{"indices_zero_based": [0, 0, 0, 0], "value_cm-1": 24.0}],
    },
)
qvalue = 0.2
pot = trinity_qff_potential(raw, [[0.0, 0.0, 0.0]])
e, _ = evaluate_physical_potential(
    pot, np.array([qvalue]), np.array([[qvalue * 0.529177210903, 0.0, 0.0]]), {}, []
)
np.testing.assert_allclose(e, (50 * qvalue * qvalue + 2 * qvalue**3 + qvalue**4) * 29979.2458)
from matrix_rovib.lam_accuracy import qualify_lam_accuracy

surface, local = reference_problem()
local["variables"] = []
accuracy = qualify_lam_accuracy(surface, local, dict(maximum_grid_sizes=[19], maximum_rounds=3))
assert accuracy.report["converged"], accuracy.report
rejected = qualify_lam_accuracy(
    surface, local, dict(axes=["grid"], maximum_grid_sizes=[9], maximum_rounds=1)
)
assert not rejected.report["converged"]
request["options"]["nonlinear_uncertainty"] = dict(
    profile_parameters=["barrier"],
    parametric_samples=4,
    block_keys=["a", "b", "a", "b", "a", "b", "a"],
    block_bootstrap_samples=2,
    max_nfev=30,
)
uncertain = fit_structure_pes_spectra(producer, request)
assert uncertain["nonlinear_uncertainty"]["complete"], uncertain["nonlinear_uncertainty"]
import subprocess, sys

configured_surface = configured(values)["a"]
configured_truth = solve_lam_rotation(configured_surface, j_values=(0, 1), lam_state_count=5)
configured_rows = [
    dict(
        lower=dict(J=0, reference_index=0),
        upper=dict(J=1, reference_index=k),
        frequency_MHz=float(
            configured_truth.blocks[1].energies_MHz[k] - configured_truth.blocks[0].energies_MHz[0]
        ),
        uncertainty_MHz=0.1,
    )
    for k in (0, 1, 2, 3, 4, 7, 13)
]
configured_request = dict(
    schema="matrix.lock.structure_pes_fit.v1",
    producer=configured.to_specification(),
    variables=[
        dict(
            name="bond",
            kind="structure",
            initial=values["bond"],
            scale=0.01,
            lower=-0.02,
            upper=0.02,
        ),
        dict(
            name="curvature",
            kind="pes",
            initial=values["curvature"],
            scale=1.0e6,
            lower=0.0,
            upper=2.0e7,
            prior=dict(value=values["curvature"], sigma=1.0e6),
        ),
    ],
    datasets=[
        dict(
            system="a",
            request=dict(
                schema="matrix.lock.lam_spectral_fit.v1",
                lam_states=5,
                variables=[],
                observations=configured_rows,
            ),
        )
    ],
)
with tempfile.TemporaryDirectory() as temp:
    request_path = Path(temp) / "request.json"
    request_path.write_text(json.dumps(configured_request))
    output_path = Path(temp) / "fit.json"
    cli_process = subprocess.run(
        [
            sys.executable,
            "-m",
            "matrix_cli",
            "lock",
            "fit-global",
            str(request_path),
            "--out",
            str(output_path),
        ],
        check=False,
        env=dict(os.environ, MATRIX_HOME=str(root)),
        capture_output=True,
        text=True,
    )
    assert cli_process.returncode == 0, (
        cli_process.stdout
        + cli_process.stderr
        + (output_path.read_text() if output_path.exists() else "")
    )
    cli_result = json.loads(output_path.read_text())
    assert cli_result["success"], cli_result
point2 = dict(serialized_producer_roundtrip=True, trinity_qff_units_and_factorials=True)
point2["configured_cli_fit_verified"] = True
from matrix_vpt2_vci.zaff_qff import dimensionless_normal_displacements
from matrix_smith import build_gic_b_matrix

chart_reference = configured.systems["a"][1]
b = np.asarray(
    build_gic_b_matrix(
        chart_reference.definition, coordinates_angstrom=chart_reference.reference_angstrom
    ).rows
)
coordinate = np.zeros(chart_reference.definition.rank)
coordinate[-1] = 1.0
normal = np.linalg.solve(
    np.vstack((b, chart_reference.rigid_constraint_rows)), np.r_[coordinate, np.zeros(6)]
)
mode = normal * np.sqrt(np.repeat(chart_reference.masses_amu, 3))
mode /= np.linalg.norm(mode)
displacement = dimensionless_normal_displacements(
    np.array([100.0]),
    np.array([(100.0 / 5140.487143715828) ** 2]),
    mode.reshape(1, len(chart_reference.masses_amu), 3),
    chart_reference.masses_amu,
)
qff_raw = deepcopy(raw)
qff_raw["cartesian_displacement_bohr_per_dimensionless"] = displacement.tolist()
qff_raw["cubic_terms"] = []
qff_raw["semidiagonal_quartic_terms"] = []
qff_spec = configured.to_specification()
qff_spec["systems"][0]["potential"] = trinity_qff_potential(
    qff_raw, chart_reference.reference_angstrom, masses_amu=chart_reference.masses_amu
)
isotope_spec = deepcopy(qff_spec)
isotope_spec["systems"][0]["masses_amu"][2] = 2.0
qff_surface = build_physical_lam_producer(qff_spec)(values)["a"]
isotope_surface = build_physical_lam_producer(isotope_spec)(values)["a"]
np.testing.assert_array_equal(qff_surface.potential_MHz, isotope_surface.potential_MHz)
assert not np.allclose(qff_surface.F_MHz, isotope_surface.F_MHz)
point2["qff_isotope_potential_invariant"] = True
controlled_request = deepcopy(configured_request)
controlled_request["options"] = dict(
    numerical_accuracy=dict(axes=["lam_states"], maximum_fit_passes=2)
)
controlled = fit_structure_pes_spectra(controlled_request)
assert controlled["success"] and controlled["numerical_accuracy"]["converged"]
assert "numerical_accuracy" in controlled["restart_request"]["options"]
controlled_resume = fit_structure_pes_spectra(controlled["restart_request"])
assert controlled_resume["success"] and controlled_resume["numerical_accuracy"]["converged"]
point3 = accuracy.report
point3["structural_controller_restart_verified"] = True
point4 = uncertain["nonlinear_uncertainty"]
from matrix_rovib.qc_cycle import (
    prepare_qc_cycle,
    collect_qc_cycle,
    refine_qc_pes_cycle,
    apply_qc_prior,
)
from matrix_rovib.tunneling_coordinates import HARTREE_TO_MHZ

spec = configured.to_specification()
spec["systems"][0]["potential"]["energy_kind"] = "electronic"
ref = dict(coordinate=[0.0], **configured.qc_geometry("a", [0.0], values))
candidates = []
for k, qc in enumerate((-0.008, 0.008)):
    candidates.append(
        dict(
            id=f"p{k}",
            design=[[0.0, qc * qc], [0.0, 2 * qc]],
            noise_covariance=np.eye(2).tolist(),
            job=dict(
                coordinate=[qc],
                reference_coordinate=[0.0],
                system="a",
                **configured.qc_geometry("a", [qc], values),
            ),
        )
    )
with tempfile.TemporaryDirectory() as temp:
    path = prepare_qc_cycle(
        temp,
        candidates,
        ["p0", "p1"],
        atoms=["C", "C", "H", "H", "H", "O", "O", "H"],
        route="#p B3LYP/6-31G(d) Force",
        reference=ref,
        qm_prior_values=values,
        qm_prior_covariance=np.diag([0.01**2, 1.0e6**2]),
        producer_specification=spec,
        reference_energy_sigma_MHz=0.2,
    )
    partial = collect_qc_cycle(path)
    assert partial["status"] == "partial"
    ledger = json.loads(path.read_text())
    truecurv = 1.2e7
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for k, job in enumerate(ledger["jobs"]):
        source = ref if k == 0 else candidates[k - 1]["job"]
        q = source["coordinate"][0]
        xyz = np.array(source["geometry_angstrom"])
        tangent = np.array(source["cartesian_tangents_angstrom"]).reshape(-1, 1)
        energy = -100.0 + truecurv * q * q / HARTREE_TO_MHZ
        gradient = (
            tangent[:, 0]
            * (2 * truecurv * q / HARTREE_TO_MHZ)
            / float((tangent.T @ tangent).item())
        ).reshape(-1, 3)
        coordinates = (xyz @ rot + np.array([0.4, -0.6, 0.2])) / 0.529177210903
        gradient = (gradient @ rot) * 0.529177210903

        def array(label, kind, a):
            flat = np.asarray(a).reshape(-1)
            return (
                f"{label:<40} {kind} N= {len(flat):12d}\n"
                + "\n".join(
                    " ".join(
                        str(int(v)) if kind == "I" else f"{float(v):.16e}" for v in flat[i : i + 5]
                    )
                    for i in range(0, len(flat), 5)
                )
                + "\n"
            )

        fchk = (
            "LOCK spectroscopy-directed QC\nSP RB3LYP 6-31G(d)\n"
            + f"{'Total Energy':<40} R {energy:.16e}\n"
            + array("Atomic numbers", "I", [6, 6, 1, 1, 1, 8, 8, 1])
            + array("Current cartesian coordinates", "R", coordinates)
            + array("Cartesian Gradient", "R", gradient)
        )
        (Path(temp) / job["fchk"]).write_text(fchk)
        (Path(temp) / job["log"]).write_text(
            f"SCF Done: E(RB3LYP) = {energy:.16f} A.U. after 10 cycles\nNormal termination of Gaussian 16\n"
        )
    complete = collect_qc_cycle(path)
    assert complete["status"] == "collected"
    refinement = refine_qc_pes_cycle(path)
    assert refinement["verified"]
    assert abs(refinement["updated_values"]["curvature"] - truecurv) < 1.0
    assert (
        prepare_qc_cycle(
            temp,
            candidates,
            ["p0", "p1"],
            atoms=["C", "C", "H", "H", "H", "O", "O", "H"],
            route="#p B3LYP/6-31G(d) Force",
            reference=ref,
            qm_prior_values=values,
            qm_prior_covariance=np.diag([0.01**2, 1.0e6**2]),
            producer_specification=spec,
            reference_energy_sigma_MHz=0.2,
        )
        == path
    )
    patch_request = dict(
        variables=[
            dict(name="curvature", kind="pes", initial=1.0e7, scale=1.0e6),
            dict(name="bond", kind="structure", initial=0.001, scale=0.01),
        ]
    )
    updated_request = apply_qc_prior(patch_request, refinement)
    np.testing.assert_allclose(
        updated_request["prior_covariance"][0][0], refinement["updated_qm_covariance"][1][1]
    )
    assert apply_qc_prior(updated_request, refinement) == updated_request
    assert "prior" not in patch_request["variables"][0]
    predicate_request = deepcopy(patch_request)
    predicate_request["predicates"] = [
        dict(coefficients={name: 1.0}, value=value, uncertainty=sigma, source_id="QM_PES")
        for name, value, sigma in (("bond", 0.001, 0.01), ("curvature", 1.0e7, 1.0e6))
    ]
    predicate_request["predicate_covariance"] = np.diag([0.01**2, 1.0e6**2]).tolist()
    replaced = apply_qc_prior(predicate_request, refinement)
    assert not replaced["predicates"] and "predicate_covariance" not in replaced
    np.testing.assert_array_equal(replaced["prior_covariance"], updated_request["prior_covariance"])
    point5 = {key: value for key, value in refinement.items() if key != "producer"}
    # An interrupted preparation restores missing registered input files.
    missing = Path(temp) / ledger["jobs"][1]["input"]
    original = missing.read_bytes()
    missing.unlink()
    prepare_qc_cycle(
        temp,
        candidates,
        ["p0", "p1"],
        atoms=["C", "C", "H", "H", "H", "O", "O", "H"],
        route="#p B3LYP/6-31G(d) Force",
        reference=ref,
        qm_prior_values=values,
        qm_prior_covariance=np.diag([0.01**2, 1.0e6**2]),
        producer_specification=spec,
        reference_energy_sigma_MHz=0.2,
    )
    assert missing.read_bytes() == original
    point5["interrupted_preparation_restored"] = True
    point5["qc_prior_replacement_verified"] = True

# Verify every native optional polynomial family and a general ordered word.
from dataclasses import replace
from matrix_rovib.lam_fit import _offset_surface, _projected_coupled_hamiltonian
from matrix_rovib.general_lam_operator import GeneralLAMOperatorManifest, GeneralLAMOperatorTerm
from matrix_rovib.lam_surface_response import complete_surface_direction

base = chart()
rng = np.random.default_rng(23)
base = replace(
    base,
    lam_quartic_kinetic_MHz=np.full((9, 1), 1.0e-5),
    quartic_distortion_MHz=np.full((9, 5), 1.0e-5),
    sextic_distortion_MHz=np.full((9, 7), 1.0e-7),
    p2_rotational_metric_MHz=np.broadcast_to(np.eye(3) * 1.0e-4, (9, 1, 3, 3)),
    p_rotational_cubic_MHz=np.full((9, 1, 3), 1.0e-5),
    p_rotational_anticommutator_MHz=np.full((9, 1, 3, 3), 1.0e-6),
    pi2_rotation_MHz=np.array([1.0e-5, 2.0e-5, 3.0e-5]),
)
manifest = GeneralLAMOperatorManifest(
    {"word": 0.7},
    (
        GeneralLAMOperatorTerm(
            "ordered",
            "word",
            harmonics=(1,),
            functions=("cos",),
            momentum_axes=(0, 0),
            rotation_word=(0, 1, 0),
        ),
    ),
)
solved = solve_lam_rotation(base, j_values=(0, 1, 2), lam_state_count=5, operator_manifest=manifest)
direction = complete_surface_direction(base, {})
for name, a in direction.items():
    if isinstance(a, np.ndarray):
        direction[name] = rng.normal(size=a.shape) * (1.0e-4 if name == "rho" else 0.01)
direction["R_MHz"] = 0.5 * (direction["R_MHz"] + direction["R_MHz"].swapaxes(-1, -2))
direction["p2_rotational_metric_MHz"] = 0.5 * (
    direction["p2_rotational_metric_MHz"] + direction["p2_rotational_metric_MHz"].swapaxes(-1, -2)
)
factors, du = native_surface_response(
    base,
    solved,
    direction,
    manifest=manifest,
    parameters={"word": 0.7},
    operator_direction={"word": 0.03},
)
errors = []
# The displaced projected operators are polynomials of degree at most five
# (affine fields, two rho factors and two moving basis factors). The symmetric
# seven-point coefficient is exact through degree six. A resolved displacement
# avoids subtracting a sub-ULP change from a large torsional energy offset.
for J in (0, 1, 2):
    analytic = sum(np.kron(a, b) for a, b in factors[J])
    reference = _projected_coupled_hamiltonian(
        base,
        solved.basis.vectors,
        J,
        solved.basis,
        operator_manifest=manifest,
        operator_parameters_MHz={"word": 0.7},
    )
    independent = []
    for step in (0.5, 1.0):
        coefficient = np.zeros_like(reference)
        for k, weight in ((-3, -1.0), (-2, 9.0), (-1, -45.0), (1, 45.0), (2, -9.0), (3, 1.0)):
            offset = k * step
            displaced = _projected_coupled_hamiltonian(
                _offset_surface(base, direction, offset),
                solved.basis.vectors + offset * du,
                J,
                solved.basis,
                operator_manifest=manifest,
                operator_parameters_MHz={"word": 0.7 + offset * 0.03},
            )
            coefficient += weight * (displaced - reference) / (60 * step)
        error = np.linalg.norm(analytic - coefficient) / max(1.0, np.linalg.norm(analytic))
        independent.append(float(error))
        assert error < 1.0e-5
    errors.append(dict(J=J, relative_errors=independent))
point1["all_operator_families_normalized_errors"] = errors
point1["operator_check_normalization"] = "Frobenius error / max(1 MHz, Frobenius derivative norm)"
# Dense, matrix-free and directional kinetic actions share all boundary forms.
from matrix_rovib import LAMRotationSurface
from matrix_rovib.lam_rotation import solve_lam_basis, _apply_lam_hamiltonian
from matrix_rovib.lam_fit import _lam_direction_action

boundary_checks = []
for boundaries in ((False,), (True, False), (False, False)):
    dimension = len(boundaries)
    grids = tuple(
        np.arange(5) * 2 * np.pi / 5
        if periodic
        else np.linspace(-0.2 - 0.1 * axis, 0.2 + 0.1 * axis, 5)
        for axis, periodic in enumerate(boundaries)
    )
    shape = (5,) * dimension
    field = np.broadcast_to(
        100 * np.eye(dimension) + 20 * np.ones((dimension, dimension)),
        shape + (dimension, dimension),
    )
    model = LAMRotationSurface(
        coordinates=grids,
        potential_MHz=np.zeros(shape),
        F_MHz=field,
        rho=np.zeros(shape + (3, dimension)),
        R_MHz=np.broadcast_to(np.diag([1000.0, 700.0, 500.0]), shape + (3, 3)),
        periodic=boundaries,
    )
    size = int(np.prod(shape))
    basis = solve_lam_basis(model, state_count=size, primitive_basis="dvr")
    action = _apply_lam_hamiltonian(model, np.eye(size), potential=np.zeros(size))
    matrix_error = float(np.max(abs(basis.hamiltonian_MHz - action)))
    np.testing.assert_allclose(basis.hamiltonian_MHz, action, rtol=1.0e-12, atol=1.0e-8)
    direction = complete_surface_direction(model, dict(F_MHz=np.asarray(field) * 0.01))
    derivative = _lam_direction_action(model, direction, np.eye(size))
    step = 1.0e-3
    high = solve_lam_basis(
        _offset_surface(model, direction, step), state_count=size, primitive_basis="dvr"
    ).hamiltonian_MHz
    low = solve_lam_basis(
        _offset_surface(model, direction, -step), state_count=size, primitive_basis="dvr"
    ).hamiltonian_MHz
    np.testing.assert_allclose(derivative, (high - low) / (2 * step), rtol=1.0e-8, atol=1.0e-6)
    boundary_checks.append(
        dict(
            periodic=list(boundaries),
            dense_action_error_MHz=matrix_error,
            directional_error_MHz=float(np.max(abs(derivative - (high - low) / (2 * step)))),
        )
    )
point3["primitive_boundary_checks"] = boundary_checks
report = dict(
    schema="matrix.lock.automatic_physical_workflow_qualification.v1",
    point1=point1,
    point2=point2,
    point3=point3,
    point4=dict(
        complete=point4["complete"],
        profiles=point4["profiles"],
        parametric_samples=len(point4["parametric_replicates"]),
        parametric_summary=point4["parametric_summary"],
        nonlinear_prediction_intervals=point4["nonlinear_prediction_intervals"],
        jackknife_blocks=len(point4["block_jackknife"]),
        block_bootstrap_samples=len(point4["block_bootstrap"]),
        seed=point4["seed"],
    ),
    point5=point5,
    scope="Numerical/synthetic integration qualification. No GDV electronic calculation or new experimental molecular benchmark.",
    qualification_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
)
parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path)
args = parser.parse_args()
rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered)
else:
    print(rendered, end="")
