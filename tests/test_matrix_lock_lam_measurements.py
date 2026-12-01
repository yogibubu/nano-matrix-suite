"""Native observables and shared isotope parameters have a single fit path."""

from copy import deepcopy
from pathlib import Path
import runpy
import numpy as np
import pytest
from matrix_rovib import fit_lam_assigned_spectrum, fit_global_lam_spectra
from matrix_rovib.lam_global_fit import _backend, _measure, GLOBAL_LAM_FIT_SCHEMA


def problem():
    return runpy.run_path(str(Path(__file__).with_name("test_matrix_lock_fit_convergence.py")))[
        "_fit_problem"
    ]()


def test_fixed_blend_fits_observable_not_components():
    surface, request = problem()
    a, b = request["observations"]
    request["observations"] = [
        dict(
            label="blend",
            frequency_MHz=(a["frequency_MHz"] + 3 * b["frequency_MHz"]) / 4,
            uncertainty_MHz=0.01,
            components=[
                dict(lower=a["lower"], upper=a["upper"], weight=1.0),
                dict(lower=b["lower"], upper=b["upper"], weight=3.0),
            ],
        )
    ]
    result = fit_lam_assigned_spectrum(surface, request).to_dict()
    assert result["success"]
    assert abs(result["variables"][0]["value"]) < 1.0e-6
    assert result["comparisons"][0]["component_weights"] == [0.25, 0.75]


def test_native_blend_response_matches_independent_resolves():
    surface, request = problem()
    a, b = request["observations"]
    # A varying rotational tensor changes both eigenvectors and strengths.
    request["variables"] = [dict(path="R.offset.0.1", initial=12.0, scale=10.0)]
    request["dipole_au"] = [1.0, 0.7, 0.4]
    request["observations"] = [
        dict(
            frequency_MHz=0.0,
            uncertainty_MHz=1.0,
            weight_mode="native",
            components=[
                dict(lower=a["lower"], upper=a["upper"]),
                dict(lower=b["lower"], upper=b["upper"]),
            ],
        )
    ]
    context = _backend(surface, request)
    x = context["x0"]
    p, j, w = _measure(context, x, derivatives=True)
    step = 0.001
    plus = _measure(context, x + step, derivatives=False)[0]
    minus = _measure(context, x - step, derivatives=False)[0]
    np.testing.assert_allclose(j[:, 0], (plus - minus) / (2 * step), rtol=2.0e-5, atol=1.0e-6)
    assert sum(w[0]) == pytest.approx(1.0)


def test_shared_isotope_fit_and_checkpoint(tmp_path):
    from dataclasses import replace

    surface, request = problem()
    heavy = replace(surface, F_MHz=surface.F_MHz * 0.8)
    # Share a rotational correction across distinct mass-specific Hamiltonians.
    second = deepcopy(request)
    from matrix_rovib import solve_lam_rotation

    solved = solve_lam_rotation(heavy, j_values=(0, 1), lam_state_count=3)
    for obs in second["observations"]:
        obs["frequency_MHz"] = float(
            solved.blocks[1].energies_MHz[obs["upper"]["reference_index"]]
            - solved.blocks[0].energies_MHz[0]
        )
    global_request = dict(
        schema=GLOBAL_LAM_FIT_SCHEMA,
        datasets=[dict(system="light", request=request), dict(system="heavy", request=second)],
        variables=[
            dict(
                name="shared",
                initial=5.0,
                scale=10.0,
                targets=[dict(system=n, path="R.offset.0.0") for n in ("light", "heavy")],
            )
        ],
        predicates=[dict(name="shared", value=0.0, sigma=10.0)],
        options=dict(checkpoint_path=str(tmp_path / "checkpoint.json"), max_nfev=1),
    )
    initial = fit_global_lam_spectra({"light": surface, "heavy": heavy}, global_request)
    assert not initial["success"]
    global_request["options"].update(
        max_nfev=20, resume_checkpoint=str(tmp_path / "checkpoint.json")
    )
    result = fit_global_lam_spectra({"light": surface, "heavy": heavy}, global_request)
    assert result["success"]
    assert abs(result["variables"][0]["value"]) < 1.0e-6
    assert result["rank"] == 1
    assert result["data_chi_square"] < 1.0e-6
    broken = deepcopy(global_request)
    broken["variables"][0]["targets"].append(dict(system="light", path="R.offset.0.0"))
    with pytest.raises(ValueError, match="duplicate"):
        fit_global_lam_spectra({"light": surface, "heavy": heavy}, broken)


@pytest.mark.parametrize("temperature", [None, 80.0])
def test_native_blend_intensity_response_and_phase_gauge(temperature):
    from matrix_rovib.lam_measurements import native_strengths

    surface, request = problem()
    request["dipole_au"] = [1.0, 0.7, 0.4]
    request["variables"] = [dict(path="R.offset.0.1", initial=12.0, scale=10.0)]
    if temperature:
        request["temperature_K"] = temperature
    context = _backend(surface, request)
    x = context["x0"]
    s, j = native_strengths(context, x, [0, 1], derivatives=True)
    step = 0.001
    plus = native_strengths(context, x + step, [0, 1])[0]
    minus = native_strengths(context, x - step, [0, 1])[0]
    np.testing.assert_allclose(j[:, 0], (plus - minus) / (2 * step), rtol=2.0e-5, atol=1.0e-9)
    solved = context["predict"](x)[2]
    for block in solved.blocks.values():
        block.vectors[:] *= np.exp(1j * np.arange(block.vectors.shape[1]))
    sg, jg = native_strengths(context, x, [0, 1], derivatives=True)
    np.testing.assert_allclose(sg, s, atol=1.0e-13)
    np.testing.assert_allclose(jg, j, atol=1.0e-11)


@pytest.mark.parametrize("primitive", ["dvr", "fourier"])
def test_shared_potential_refinement_uses_distinct_isotope_metrics(primitive):
    from dataclasses import replace
    from matrix_rovib import LAMRotationSurface, solve_lam_rotation

    q = np.arange(11) * 2 * np.pi / 11
    light = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=80 * (1 - np.cos(q)),
        F_MHz=np.full((11, 1, 1), 100.0),
        rho=np.zeros((11, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([1000.0, 700.0, 500.0]), (11, 3, 3)),
        periodic=(True,),
    )
    heavy = replace(light, F_MHz=light.F_MHz * 0.72)
    systems = dict(light=light, heavy=heavy)
    datasets = []
    for name, surface in systems.items():
        truth = solve_lam_rotation(
            surface, j_values=(0,), lam_state_count=11, primitive_basis=primitive
        )
        observations = [
            dict(
                frequency_MHz=float(
                    truth.blocks[0].energies_MHz[k] - truth.blocks[0].energies_MHz[0]
                ),
                uncertainty_MHz=0.01,
                lower=dict(J=0, reference_index=0),
                upper=dict(J=0, reference_index=k),
            )
            for k in (1, 2, 3)
        ]
        datasets.append(
            dict(
                system=name,
                request=dict(
                    schema="matrix.lock.lam_spectral_fit.v1",
                    lam_states=11,
                    variables=[dict(path="potential.scale", initial=1.15, scale=0.2)],
                    observations=observations,
                    options=dict(primitive_basis=primitive, jacobian_scheme="analytic"),
                ),
            )
        )
    request = dict(
        schema=GLOBAL_LAM_FIT_SCHEMA,
        datasets=datasets,
        variables=[
            dict(
                name="PES",
                initial=1.15,
                scale=0.2,
                targets=[dict(system=n, path="potential.scale") for n in systems],
            )
        ],
        predicates=[dict(name="PES", value=1.0, sigma=0.2)],
        options=dict(max_nfev=20, convergence=dict(joint_tolerance=1.0e-6, line_tolerance=1.0e-7)),
    )
    result = fit_global_lam_spectra(systems, request)
    assert result["success"]
    assert result["variables"][0]["value"] == pytest.approx(1.0, abs=1.0e-7)
    assert result["rank"] == 1


def test_native_blend_moving_lam_and_k_response():
    from matrix_rovib import LAMRotationSurface

    q = np.arange(13) * 2 * np.pi / 13
    n = len(q)
    rho = np.zeros((n, 3, 1))
    rho[:, 0, 0] = 0.18
    rotation = np.broadcast_to(np.diag([120.0, 90.0, 60.0]), (n, 3, 3)).copy()
    rotation[:, 0, 0] += 12 * np.cos(q)
    rotation[:, 0, 1] = rotation[:, 1, 0] = 4 * np.sin(q)
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=120 * (1 - np.cos(q)) + 15 * np.sin(2 * q),
        F_MHz=np.full((n, 1, 1), 80.0),
        rho=rho,
        R_MHz=rotation,
        periodic=(True,),
    )
    request = dict(
        schema="matrix.lock.lam_spectral_fit.v1",
        lam_states=5,
        dipole_au=[1.0, 0.7, 0.4],
        variables=[dict(path="potential.scale", initial=1.0, scale=1.0)],
        observations=[
            dict(
                frequency_MHz=0.0,
                uncertainty_MHz=1.0,
                weight_mode="native",
                components=[
                    dict(lower=dict(J=0, reference_index=0), upper=dict(J=1, reference_index=k))
                    for k in (0, 1)
                ],
            )
        ],
        options=dict(k_contraction_states=2, basis_response_states=8, jacobian_scheme="analytic"),
    )
    context = _backend(surface, request)
    x = context["x0"]
    pred, jac, _ = _measure(context, x, derivatives=True)
    step = 0.00001
    finite = (
        _measure(context, x + step, derivatives=False)[0]
        - _measure(context, x - step, derivatives=False)[0]
    ) / (2 * step)
    np.testing.assert_allclose(jac[:, 0], finite, rtol=1.0e-4, atol=1.0e-5)


def test_blend_and_global_cli_write_valid_results(tmp_path):
    import json
    import jsonschema
    from matrix_cli.cli import main
    from matrix_rovib import write_lam_rotation_surface

    surface, request = problem()
    a, b = request["observations"]
    request["observations"] = [
        dict(
            frequency_MHz=(a["frequency_MHz"] + b["frequency_MHz"]) / 2,
            uncertainty_MHz=0.01,
            components=[dict(lower=o["lower"], upper=o["upper"]) for o in (a, b)],
        )
    ]
    write_lam_rotation_surface(tmp_path / "surface.npz", surface)
    path = tmp_path / "blend.json"
    path.write_text(json.dumps(request))
    output = tmp_path / "blend-result.json"
    assert (
        main(
            [
                "lock",
                "fit-lam",
                str(tmp_path / "surface.npz"),
                str(path),
                "--out",
                str(output),
                "--fitted-surface",
                str(tmp_path / "fitted.npz"),
            ]
        )
        == 0
    )
    result = json.loads(output.read_text())
    assert result["success"]
    schema_root = Path(__file__).resolve().parents[1] / "docs" / "schemas"
    jsonschema.validate(
        result,
        json.loads((schema_root / "matrix.lock.lam_spectral_fit_result.v1.json").read_text()),
    )
    global_request = dict(
        schema=GLOBAL_LAM_FIT_SCHEMA,
        systems=[dict(name="x", surface="surface.npz")],
        datasets=[dict(system="x", request=request)],
        variables=[
            dict(name="x", initial=5.0, scale=10.0, targets=[dict(system="x", path="R.offset.0.0")])
        ],
    )
    path = tmp_path / "joint.json"
    path.write_text(json.dumps(global_request))
    output = tmp_path / "joint-result.json"
    assert main(["lock", "fit-global", str(path), "--out", str(output)]) == 0
    global_result = json.loads(output.read_text())
    assert global_result["success"]
    jsonschema.validate(
        global_result,
        json.loads(
            (schema_root / "matrix.lock.global_lam_spectral_fit_result.v1.json").read_text()
        ),
    )
    from referencing import Registry, Resource
    from referencing.jsonschema import DRAFT202012

    registry = Registry().with_resources(
        (
            p.name,
            Resource.from_contents(json.loads(p.read_text()), default_specification=DRAFT202012),
        )
        for p in schema_root.glob("matrix.lock.*.json")
    )
    jsonschema.Draft202012Validator(
        json.loads((schema_root / "matrix.lock.global_lam_spectral_fit.v1.json").read_text()),
        registry=registry,
    ).validate(global_request)


def test_validation_covariance_does_not_condition_training_measurements():
    surface, request = problem()
    a, b = request["observations"]
    b["role"] = "validation"
    b["frequency_MHz"] += 100.0
    request["covariance_MHz2"] = [[0.0001, 0.00009], [0.00009, 0.0001]]
    global_request = dict(
        schema=GLOBAL_LAM_FIT_SCHEMA,
        datasets=[dict(system="x", request=request)],
        variables=[
            dict(name="x", initial=5.0, scale=10.0, targets=[dict(system="x", path="R.offset.0.0")])
        ],
    )
    result = fit_global_lam_spectra({"x": surface}, global_request)
    assert result["success"]
    assert abs(result["variables"][0]["value"]) < 1.0e-6
    assert result["metrics"]["validation_count"] == 1
    assert result["data_chi_square"] < 1.0e-8
    assert result["comparisons"][1]["calculated_minus_observed_MHz"] == pytest.approx(
        -100.0, abs=1.0e-6
    )
