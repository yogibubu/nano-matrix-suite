from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from matrix_rovib import (
    ElectronSpin,
    NativeRotorParameters,
    NuclearSpin,
    SpinHyperfineModel,
    fit_assigned_spectrum,
    fit_lam_assigned_spectrum,
    fit_global_assigned_spectra,
    hellmann_feynman_diagonal,
    lam_idiag_energy_order_level,
    LAMRotationSurface,
    read_assigned_spectrum,
    solve_spin_hyperfine_rotor,
    solve_lam_rotation,
    solve_transition_term_values,
    write_spectral_fit_catalog_csv,
    write_spectral_fit_diagnostics_plot,
    write_native_line_table,
)
from matrix_rovib.lam_fit import _apply_lam_variables, _lam_variable, _overlap_mappings


def _selector(level):
    return {name: getattr(level, name) for name in ("N", "two_J", "two_F", "Ka", "Kc")}


def test_lam_overlap_tracking_accepts_a_completed_boundary_degeneracy():
    primitive = np.eye(3, dtype=complex)
    mapping, diagnostics = _overlap_mappings(
        {0: (np.asarray([0.0, 1.0, 1.0]), primitive)},
        {0: (np.asarray([0.0, 1.0]), primitive[:, :2])},
    )

    assert mapping == {0: {0: 0, 1: 1}}
    assert diagnostics["minimum_state_overlap"] == pytest.approx(1.0)
    assert diagnostics["minimum_principal_overlap"] == pytest.approx(1.0)


def _closed_shell_request(truth, selectors, variables, priors=False):
    solved = solve_spin_hyperfine_rotor(truth, SpinHyperfineModel(), n_values=(0, 1, 2))
    levels = [level for block in solved.blocks for level in block.levels]
    ground = next(level for level in levels if (level.N, level.Ka, level.Kc) == (0, 0, 0))
    observations = []
    for index, quantum in enumerate(selectors):
        upper = next(level for level in levels if (level.N, level.Ka, level.Kc) == quantum)
        observations.append(
            {
                "label": f"synthetic-{index}",
                "frequency_MHz": upper.energy_MHz - ground.energy_MHz,
                "uncertainty_MHz": 0.01,
                "lower": _selector(ground),
                "upper": _selector(upper),
            }
        )
    return {
        "schema": "matrix.lock.spectral_fit.v1",
        "n_values": [0, 1, 2],
        "variables": variables,
        "observations": observations,
        "options": {"diagonalizer_backend": "numpy", "max_nfev": 100},
    }


def test_general_closed_shell_fit_recovers_rotational_constants():
    truth = NativeRotorParameters(A_MHz=10_000.0, B_MHz=6_000.0, C_MHz=4_000.0)
    request = _closed_shell_request(
        truth,
        ((1, 0, 1), (1, 1, 1), (1, 1, 0), (2, 0, 2), (2, 1, 2), (2, 2, 0)),
        [
            {
                "name": "A",
                "path": "rotor.A_MHz",
                "initial": 9700.0,
                "scale": 1000.0,
                "lower": 100.0,
            },
            {
                "name": "B",
                "path": "rotor.B_MHz",
                "initial": 6200.0,
                "scale": 1000.0,
                "lower": 100.0,
            },
            {
                "name": "C",
                "path": "rotor.C_MHz",
                "initial": 3900.0,
                "scale": 1000.0,
                "lower": 100.0,
            },
        ],
    )
    start = NativeRotorParameters(A_MHz=9700.0, B_MHz=6200.0, C_MHz=3900.0)
    result = fit_assigned_spectrum(start, SpinHyperfineModel(), request)

    assert result.payload["status"] == "converged"
    assert result.payload["optimizer"]["jacobian"] == "compiled Hellmann-Feynman"
    assert result.payload["optimizer"]["state_tracking"] == "overlap"
    assert result.payload["identifiability"]["data"]["rank"] == 3
    assert result.payload["automatic_model_selection"]["schema"] == (
        "matrix.lock.model_selection.v1"
    )
    assert result.payload["automatic_model_selection"]["physical_group_order"] == [
        "rigid_rotation"
    ]
    assert result.payload["uncertainty_analysis"]["experimental_only"]["rank"] == 3
    assert all(
        item["calculated_standard_uncertainty_MHz"] is not None
        for item in result.payload["comparisons"]
    )
    assert [item["value"] for item in result.payload["variables"]] == pytest.approx(
        [10_000.0, 6_000.0, 4_000.0], abs=2.0e-7
    )


def test_blended_line_uses_component_weights():
    parameters = NativeRotorParameters(A_MHz=10_000.0, B_MHz=6_000.0, C_MHz=4_000.0)
    solution = solve_spin_hyperfine_rotor(parameters, SpinHyperfineModel(), n_values=(0, 1))
    levels = [level for block in solution.blocks for level in block.levels]
    ground = next(level for level in levels if level.N == 0)
    uppers = [level for level in levels if level.N == 1][:2]
    centroid = (2.0 * uppers[0].energy_MHz + uppers[1].energy_MHz) / 3.0
    request = {
        "schema": "matrix.lock.spectral_fit.v1",
        "n_values": [0, 1],
        "variables": [
            {"name": "A", "path": "rotor.A_MHz", "initial": 9900.0, "scale": 1000.0, "lower": 100.0}
        ],
        "observations": [
            {
                "frequency_MHz": centroid - ground.energy_MHz,
                "uncertainty_MHz": 0.01,
                "components": [
                    {"lower": _selector(ground), "upper": _selector(uppers[0]), "weight": 2.0},
                    {"lower": _selector(ground), "upper": _selector(uppers[1]), "weight": 1.0},
                ],
            }
        ],
        "options": {"diagonalizer_backend": "numpy"},
    }
    result = fit_assigned_spectrum(parameters, SpinHyperfineModel(), request)
    assert result.payload["comparisons"][0]["blend_components"] == 2
    assert result.payload["metrics"]["maximum_absolute_residual_MHz"] < 1.0e-8


def test_theoretical_prior_restores_augmented_rank_without_hiding_data_rank():
    truth = NativeRotorParameters(A_MHz=10_000.0, B_MHz=6_000.0, C_MHz=4_000.0)
    variables = [
        {"name": "A", "path": "rotor.A_MHz", "initial": 9800.0, "scale": 1000.0, "lower": 100.0},
        {
            "name": "B",
            "path": "rotor.B_MHz",
            "initial": 5900.0,
            "scale": 1000.0,
            "lower": 100.0,
            "prior": {"value": 6000.0, "sigma": 20.0},
        },
    ]
    request = _closed_shell_request(truth, ((1, 1, 1),), variables)
    result = fit_assigned_spectrum(truth, SpinHyperfineModel(), request)

    assert result.payload["identifiability"]["identifiable_from_data"] is False
    assert result.payload["identifiability"]["data"]["rank"] == 1
    assert result.payload["identifiability"]["identifiable_with_priors"] is True
    assert result.payload["status"] == "converged"


def test_rank_deficient_fit_is_not_certified_as_successful():
    truth = NativeRotorParameters(A_MHz=10_000.0, B_MHz=6_000.0, C_MHz=4_000.0)
    request = _closed_shell_request(
        truth,
        ((1, 1, 1),),
        [
            {
                "name": "A",
                "path": "rotor.A_MHz",
                "initial": 9800.0,
                "scale": 1000.0,
                "lower": 100.0,
            },
            {
                "name": "B",
                "path": "rotor.B_MHz",
                "initial": 5900.0,
                "scale": 1000.0,
                "lower": 100.0,
            },
        ],
    )
    result = fit_assigned_spectrum(truth, SpinHyperfineModel(), request)
    assert result.payload["status"] == "rank_deficient"
    assert result.payload["success"] is False


def test_ho2_literature_fit_is_real_weighted_fit_and_schema_valid():
    root = Path(__file__).resolve().parents[1]
    fixture = json.loads((root / "tests/fixtures/lock/ho2_chance_1995.json").read_text())
    request = json.loads((root / "tests/fixtures/lock/ho2_chance_1995_fit.json").read_text())
    rotor = fixture["rotor"]
    parameters = NativeRotorParameters(
        rotor["A_MHz"],
        rotor["B_MHz"],
        rotor["C_MHz"],
        tuple(rotor["quartic_MHz"]),
        reduction=rotor["reduction"],
        representation=rotor["representation"],
    )
    electron = fixture["spin_hyperfine"]["electron"]
    nucleus = fixture["spin_hyperfine"]["nuclei"][0]
    model = SpinHyperfineModel(
        electron=ElectronSpin(
            electron["two_S"],
            electron["isotropic_spin_rotation_MHz"],
            tuple(electron["anisotropic_spin_rotation_tensor_MHz"]),
        ),
        nuclei=(
            NuclearSpin(
                nucleus["label"],
                nucleus["two_I"],
                fermi_contact_MHz=nucleus["fermi_contact_MHz"],
                electron_nuclear_dipolar_tensor_MHz=tuple(
                    nucleus["electron_nuclear_dipolar_tensor_MHz"]
                ),
            ),
        ),
    )
    result = fit_assigned_spectrum(parameters, model, request)
    schemas = root / "docs/schemas"
    Draft202012Validator(
        json.loads((schemas / "matrix.lock.spectral_fit.v1.json").read_text())
    ).validate(request)
    Draft202012Validator(
        json.loads((schemas / "matrix.lock.spectral_fit_result.v1.json").read_text())
    ).validate(result.to_dict())

    assert result.payload["status"] == "converged"
    assert result.payload["optimizer"]["jacobian"] == "compiled Hellmann-Feynman"
    assert result.payload["optimizer"]["state_tracking"] == "overlap"
    assert result.payload["identifiability"]["data"]["rank"] == 3
    assert result.payload["metrics"]["rms_residual_MHz"] < 0.04
    assert [item["value"] for item in result.payload["variables"]] == pytest.approx(
        [-16662.2838, -27.5908, -7.9599], abs=5.0e-4
    )


def test_matrix_lock_fit_spectrum_cli(tmp_path, capsys):
    from matrix_cli import main as matrix_main

    xyzin = tmp_path / "closed-shell.xyzin"
    xyzin.write_text(
        "1\nfit test\nH 0 0 0\n\n#ROTATIONAL\n"
        "rotor_type = asymmetric\nrepresentation = Ir\n"
        "A_MHz = 9700.0\nB_MHz = 6200.0\nC_MHz = 3900.0\n",
        encoding="utf-8",
    )
    truth = NativeRotorParameters(A_MHz=10_000.0, B_MHz=6_000.0, C_MHz=4_000.0)
    request = _closed_shell_request(
        truth,
        ((1, 0, 1), (1, 1, 1), (1, 1, 0), (2, 0, 2), (2, 1, 2), (2, 2, 0)),
        [
            {"name": "A", "path": "rotor.A_MHz", "scale": 1000.0, "lower": 100.0},
            {"name": "B", "path": "rotor.B_MHz", "scale": 1000.0, "lower": 100.0},
            {"name": "C", "path": "rotor.C_MHz", "scale": 1000.0, "lower": 100.0},
        ],
    )
    request_path = tmp_path / "fit.json"
    request_path.write_text(json.dumps(request), encoding="utf-8")
    output = tmp_path / "result.json"
    fitted_xyzin = tmp_path / "fitted.xyzin"

    status = matrix_main(
        [
            "lock",
            "fit-spectrum",
            str(xyzin),
            str(request_path),
            "--out",
            str(output),
            "--fitted-xyzin",
            str(fitted_xyzin),
        ],
        repo_root=Path(__file__).resolve().parents[1],
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert status == 0
    assert payload["status"] == "converged"
    assert payload["identifiability"]["data"]["rank"] == 3
    assert "A_MHZ = 10000" in fitted_xyzin.read_text(encoding="utf-8")
    assert "#SPIN_HYPERFINE" in fitted_xyzin.read_text(encoding="utf-8")
    assert "Wrote LOCK spectral fit" in capsys.readouterr().out


def test_native_line_table_and_spfit_compatibility_import(tmp_path):
    observation = {
        "label": "one",
        "dataset": "lab",
        "frequency_MHz": 10000.0,
        "uncertainty_MHz": 0.02,
        "lower": {"N": 0, "two_J": 0, "two_F": 0, "Ka": 0, "Kc": 0},
        "upper": {"N": 1, "two_J": 2, "two_F": 2, "Ka": 0, "Kc": 1},
    }
    table = write_native_line_table(tmp_path / "lines.csv", [observation])
    restored = read_assigned_spectrum(table)
    assert restored[0]["upper"] == observation["upper"]

    qn = "".join(f"{value:3d}" for value in (1, 0, 1, 0, 0, 0)) + " " * 18
    spfit = tmp_path / "legacy.lin"
    spfit.write_text(f"{qn}{10000.0:15.6f} {0.02:10.4f} 1.000E+000\n")
    imported = read_assigned_spectrum(spfit)
    assert imported[0]["upper"]["N"] == 1
    assert imported[0]["lower"]["N"] == 0


def test_term_values_and_scientific_outputs(tmp_path):
    truth = NativeRotorParameters(A_MHz=10_000.0, B_MHz=6_000.0, C_MHz=4_000.0)
    solved = solve_spin_hyperfine_rotor(truth, SpinHyperfineModel(), n_values=(1, 2))
    levels = [level for block in solved.blocks for level in block.levels]
    selected = levels[:3] + levels[-3:]
    request = {
        "schema": "matrix.lock.spectral_fit.v1",
        "n_values": [1, 2],
        "variables": [
            {"name": "A", "path": "rotor.A_MHz", "initial": 9800.0, "scale": 1000.0},
            {"name": "B", "path": "rotor.B_MHz", "initial": 6100.0, "scale": 1000.0},
            {"name": "C", "path": "rotor.C_MHz", "initial": 3900.0, "scale": 1000.0},
        ],
        "observations": [
            {
                "label": f"term-{index}",
                "dataset": "term-values",
                "energy_MHz": level.energy_MHz,
                "uncertainty_MHz": 0.02,
                "state": _selector(level),
            }
            for index, level in enumerate(selected)
        ],
    }
    result = fit_assigned_spectrum(
        NativeRotorParameters(9800.0, 6100.0, 3900.0), SpinHyperfineModel(), request
    )
    catalog = write_spectral_fit_catalog_csv(tmp_path / "catalog.csv", result)
    plot = write_spectral_fit_diagnostics_plot(tmp_path / "residuals.svg", result)
    assert result.payload["status"] == "converged"
    assert all(item["kind"] == "term_value" for item in result.payload["comparisons"])
    assert "calculated_standard_uncertainty_MHz" in catalog.read_text(encoding="utf-8")
    assert plot.read_text(encoding="utf-8").lstrip().startswith("<?xml")


def test_simple_lock_fit_cli_uses_native_table(tmp_path):
    from matrix_cli import main as matrix_main

    xyzin = tmp_path / "simple.xyzin"
    xyzin.write_text(
        "1\nsimple fit\nH 0 0 0\n\n#ROTATIONAL\n"
        "rotor_type = asymmetric\nrepresentation = Ir\n"
        "A_MHz = 9700.0\nB_MHz = 6200.0\nC_MHz = 3900.0\n",
        encoding="utf-8",
    )
    truth = NativeRotorParameters(10_000.0, 6_000.0, 4_000.0)
    request = _closed_shell_request(
        truth,
        ((1, 0, 1), (1, 1, 1), (1, 1, 0), (2, 0, 2), (2, 1, 2), (2, 2, 0)),
        [],
    )
    lines = write_native_line_table(tmp_path / "assigned.csv", request["observations"])
    result = tmp_path / "fit.json"
    status = matrix_main(
        [
            "lock",
            "fit",
            str(xyzin),
            str(lines),
            "--vary",
            "A,B,C",
            "--out",
            str(result),
            "--catalog",
            str(tmp_path / "catalog.csv"),
            "--plot",
            str(tmp_path / "residuals.svg"),
        ],
        repo_root=Path(__file__).resolve().parents[1],
    )
    assert status == 0
    assert json.loads(result.read_text(encoding="utf-8"))["status"] == "converged"
    assert (tmp_path / "catalog.csv").is_file()
    assert (tmp_path / "residuals.svg").is_file()


def test_hellmann_feynman_batch_matches_direct_expectation_values():
    vectors = np.asarray([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / np.sqrt(2.0)
    operators = np.asarray([np.diag([2.0, 4.0]), [[0.0, 1.0], [1.0, 0.0]]])
    result = hellmann_feynman_diagonal(vectors, operators, backend="python")
    assert np.allclose(result, [[3.0, 3.0], [1.0, -1.0]], atol=1.0e-14)


def test_lam_fit_recovers_fourier_potential_and_tracks_states():
    q = np.arange(24, dtype=float) * (2.0 * np.pi / 24.0)
    base = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=np.full(24, 120.0),
        F_MHz=np.full((24, 1, 1), 900.0),
        rho=np.zeros((24, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (24, 3, 3)),
        periodic=(True,),
    )
    truth = LAMRotationSurface(
        **{**base.__dict__, "potential_MHz": 120.0 - 120.0 * np.cos(2.0 * q)}
    )
    solved = solve_lam_rotation(
        truth, j_values=(0,), lam_state_count=5, diagonalizer_backend="numpy"
    )
    energies = solved.blocks[0].energies_MHz
    observations = []
    for upper in (1, 2, 3):
        observations.append(
            {
                "label": f"torsion-{upper}",
                "frequency_MHz": float(energies[upper] - energies[0]),
                "uncertainty_MHz": 0.01,
                "lower": {"J": 0, "Ka": 0, "Kc": 0, "torsional_state": 0, "reference_index": 0},
                "upper": {
                    "J": 0,
                    "Ka": 0,
                    "Kc": 0,
                    "torsional_state": upper,
                    "reference_index": upper,
                },
            }
        )
    request = {
        "schema": "matrix.lock.lam_spectral_fit.v1",
        "lam_states": 5,
        "variables": [
            {
                "name": "V2",
                "path": "potential.cos.2",
                "initial": 2.0 / 3.0,
                "scale": 0.2,
                "lower": 0.0,
                "upper": 2.0,
                "multiplier": -120.0,
                "prior": {"value": 1.0, "sigma": 1000.0},
            }
        ],
        "predicates": [
            {
                "name": "qm-barrier",
                "path_pattern": "potential.cos.*",
                "value": 1.0,
                "sigma": 0.5,
                "source": "CCSD(T)",
            }
        ],
        "observations": observations,
        "options": {
            "tracking": "overlap",
            "diagonalizer_backend": "numpy",
            "assembly_backend": "python",
            "workers": 2,
            "jacobian_workers": 2,
            "block_workers": 1,
        },
    }
    result = fit_lam_assigned_spectrum(base, request)
    schemas = Path(__file__).resolve().parents[1] / "docs/schemas"
    Draft202012Validator(
        json.loads((schemas / "matrix.lock.lam_spectral_fit.v1.json").read_text())
    ).validate(request)
    Draft202012Validator(
        json.loads((schemas / "matrix.lock.lam_spectral_fit_result.v1.json").read_text())
    ).validate(result.to_dict())
    assert result.payload["status"] == "converged"
    assert result.payload["variables"][0]["value"] == pytest.approx(1.0, abs=2.0e-5)
    assert result.payload["variables"][0]["physical_coefficient"] == pytest.approx(
        -120.0, abs=2.0e-5
    )
    assert result.payload["metrics"]["prior_count"] == 1
    assert result.payload["metrics"]["predicate_count"] == 1
    assert result.payload["predicates"][0]["path"] == "potential.cos.2"
    assert result.payload["parallelism"]["jacobian_workers"] == 2
    assert result.payload["metrics"]["rms_residual_MHz"] < 1.0e-6


def test_multi_lam_analytic_response_fits_fourier_metrics_and_rho():
    size = 5
    q = np.arange(size, dtype=float) * (2.0 * np.pi / size)
    shape = (size, size)
    potential = 50.0 * (2.0 - np.cos(q[:, None]) - np.cos(q[None, :]))
    F = np.zeros(shape + (2, 2))
    F[..., 0, 0], F[..., 1, 1] = 700.0, 850.0
    F[..., 0, 1] = F[..., 1, 0] = 20.0
    rho = np.zeros(shape + (3, 2))
    rho[..., 0, 0], rho[..., 1, 1] = 0.03, 0.04
    rotation = np.broadcast_to(
        np.diag([10_000.0, 6_000.0, 4_000.0]), shape + (3, 3)
    ).copy()
    spin_key = "electron:anisotropic_spin_rotation_tensor_MHz"
    base = LAMRotationSurface(
        coordinates=(q, q),
        potential_MHz=potential,
        F_MHz=F,
        rho=rho,
        R_MHz=rotation,
        periodic=(True, True),
        spin_tensor_surfaces_MHz={spin_key: np.ones(shape + (6,))},
    )
    definitions = [
        {
            "name": "V11",
            "path": "potential.fourier.cos,cos.1,1",
            "initial": 0.8,
            "scale": 0.1,
            "lower": 0.0,
            "upper": 2.0,
            "multiplier": 20.0,
        },
        {
            "name": "F1",
            "path": "F.fourier.cos,constant.1,0.0.0",
            "initial": 0.8,
            "scale": 0.1,
            "lower": 0.0,
            "upper": 2.0,
            "multiplier": 20.0,
        },
        {
            "name": "rho1",
            "path": "rho.fourier.cos,constant.1,0.0.0",
            "initial": 0.8,
            "scale": 0.1,
            "lower": 0.0,
            "upper": 2.0,
            "multiplier": 0.005,
        },
        {
            "name": "R1",
            "path": "R.fourier.cos,constant.1,0.0.0",
            "initial": 0.8,
            "scale": 0.1,
            "lower": 0.0,
            "upper": 2.0,
            "multiplier": 50.0,
        },
    ]
    variables = tuple(
        _lam_variable(item, base, index) for index, item in enumerate(definitions)
    )
    truth_surface = _apply_lam_variables(base, variables, np.ones(4))
    truth = solve_lam_rotation(
        truth_surface, j_values=(0, 1, 2), lam_state_count=12, diagonalizer_backend="numpy"
    )
    pairs = (
        (0, 0, 0, 1),
        (0, 0, 0, 2),
        (0, 0, 1, 0),
        (0, 0, 1, 1),
        (0, 1, 1, 2),
        (1, 0, 2, 0),
        (1, 1, 2, 2),
        (1, 3, 2, 5),
        (2, 0, 2, 4),
        (2, 1, 2, 7),
    )
    observations = []
    for index, (Jl, il, Ju, iu) in enumerate(pairs):
        frequency = float(
            truth.blocks[Ju].energies_MHz[iu] - truth.blocks[Jl].energies_MHz[il]
        )
        if frequency < 0.0:
            Jl, il, Ju, iu, frequency = Ju, iu, Jl, il, -frequency
        observations.append(
            {
                "label": f"multi-{index}",
                "frequency_MHz": frequency,
                "uncertainty_MHz": 0.05,
                "lower": {"J": Jl, "reference_index": il},
                "upper": {"J": Ju, "reference_index": iu},
            }
        )
    result = fit_lam_assigned_spectrum(
        base,
        {
            "schema": "matrix.lock.lam_spectral_fit.v1",
            "lam_states": 12,
            "variables": definitions,
            "observations": observations,
            "options": {
                "tracking": "overlap",
                "diagonalizer_backend": "numpy",
                "assembly_backend": "python",
                "jacobian_scheme": "analytic",
                "basis_response_states": 13,
                "max_nfev": 30,
            },
        },
    )
    assert result.payload["status"] == "converged"
    assert result.payload["optimizer"]["jacobian"].startswith("analytic")
    assert [item["value"] for item in result.payload["variables"]] == pytest.approx(
        np.ones(4), abs=3.0e-7
    )
    assert result.payload["metrics"]["rank"] == 4
    assert result.payload["metrics"]["rms_residual_MHz"] < 1.0e-7

    spin_variable = _lam_variable(
        {"name": "spin", "path": f"spin.{spin_key}.scale", "initial": 1.25},
        base,
        0,
    )
    scaled = _apply_lam_variables(base, (spin_variable,), np.asarray([1.25]))
    assert scaled.spin_tensor_surfaces_MHz[spin_key] == pytest.approx(1.25)


def test_transition_network_recovers_anchored_term_values():
    result = solve_transition_term_values(
        (
            {"lower_id": "a", "upper_id": "b", "frequency_MHz": 100.0},
            {"lower_id": "b", "upper_id": "c", "frequency_MHz": 50.0},
            {"lower_id": "a", "upper_id": "c", "frequency_MHz": 150.0},
        ),
        ({"state_id": "a", "energy_MHz": 10.0, "uncertainty_MHz": 0.1},),
    )

    assert result.energies_MHz == pytest.approx({"a": 10.0, "b": 110.0, "c": 160.0})
    assert result.floating_components == ()
    assert max(abs(value) for value in result.transition_residuals_MHz) < 1.0e-10


def test_idiag_energy_order_transfers_anchor_rank_to_coupled_species():
    def level(index, energy, symmetry, Ka, Kc):
        return SimpleNamespace(
            index=index, energy_MHz=energy, lam_symmetry=symmetry,
            torsional_state=0, Ka=Ka, Kc=Kc,
        )

    anchor = (
        level(0, 0.0, "A/A", 0, 2),
        level(1, 10.0, "A/A", 1, 2),
        level(2, 20.0, "A/A", 1, 1),
    )
    coupled = (
        level(3, 100.0, "A/E+", 1, 1),
        level(4, 110.0, "A/E+", 0, 2),
        level(5, 120.0, "A/E+", 1, 2),
    )
    result = SimpleNamespace(blocks={2: SimpleNamespace(levels=anchor + coupled)})

    selected = lam_idiag_energy_order_level(
        result, J=2, Ka=1, Kc=2, lam_symmetry="A/E+"
    )

    assert selected.index == 4


def test_transition_network_converges_for_microwave_scale_and_khz_weights():
    energies = {f"s{i}": 12_000.0 * i + 0.137 * i * i for i in range(30)}
    transitions = []
    for index in range(29):
        for step in (1, 2):
            if index + step >= 30:
                continue
            lower, upper = f"s{index}", f"s{index + step}"
            transitions.append(
                {
                    "lower_id": lower,
                    "upper_id": upper,
                    "frequency_MHz": energies[upper] - energies[lower],
                    "uncertainty_MHz": 0.010,
                }
            )
    result = solve_transition_term_values(transitions, solver_tolerance=1.0e-15)
    assert max(abs(value) for value in result.transition_residuals_MHz) < 1.0e-8


def test_lam_fit_resolves_persistent_states_without_ka_kc_labels():
    q = np.arange(24, dtype=float) * (2.0 * np.pi / 24.0)
    base = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=np.full(24, 120.0),
        F_MHz=np.full((24, 1, 1), 900.0),
        rho=np.zeros((24, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (24, 3, 3)),
        periodic=(True,),
    )
    initial_surface = LAMRotationSurface(
        **{**base.__dict__, "potential_MHz": 120.0 - 80.0 * np.cos(2.0 * q)}
    )
    truth_surface = LAMRotationSurface(
        **{**base.__dict__, "potential_MHz": 120.0 - 120.0 * np.cos(2.0 * q)}
    )
    initial = solve_lam_rotation(
        initial_surface, j_values=(0,), lam_state_count=5, diagonalizer_backend="numpy"
    )
    truth = solve_lam_rotation(
        truth_surface, j_values=(0,), lam_state_count=5, diagonalizer_backend="numpy"
    )

    def state(index):
        return {
            "J": 0,
            "state_id": f"torsion-{index}",
            "reference_energy_MHz": float(initial.blocks[0].energies_MHz[index]),
            "torsional_state": index,
        }

    request = {
        "schema": "matrix.lock.lam_spectral_fit.v1",
        "lam_states": 5,
        "variables": [
            {
                "name": "V2",
                "path": "potential.cos.2",
                "initial": 2.0 / 3.0,
                "scale": 0.2,
                "lower": 0.0,
                "upper": 2.0,
                "multiplier": -120.0,
            }
        ],
        "observations": [
            {
                "frequency_MHz": float(
                    truth.blocks[0].energies_MHz[index] - truth.blocks[0].energies_MHz[0]
                ),
                "uncertainty_MHz": 0.01,
                "lower": state(0),
                "upper": state(index),
            }
            for index in (1, 2, 3)
        ],
        "options": {
            "tracking": "overlap",
            "diagonalizer_backend": "numpy",
            "assembly_backend": "python",
        },
    }
    result = fit_lam_assigned_spectrum(base, request)

    assert result.payload["status"] == "converged"
    assert result.payload["variables"][0]["value"] == pytest.approx(1.0, abs=2.0e-5)
    assert len(result.payload["state_assignments"]) == 4
    assert result.payload["metrics"]["rms_residual_MHz"] < 1.0e-6


def test_global_fit_handles_two_isotopologues_and_shared_dataset_contract():
    first = NativeRotorParameters(10_000.0, 6_000.0, 4_000.0)
    second = NativeRotorParameters(9_000.0, 5_500.0, 3_700.0)

    def lines(parameters, system):
        solved = solve_spin_hyperfine_rotor(parameters, SpinHyperfineModel(), n_values=(0, 1))
        levels = [level for block in solved.blocks for level in block.levels]
        ground = next(level for level in levels if level.N == 0)
        return [
            {
                "dataset": f"{system}-microwave",
                "frequency_MHz": level.energy_MHz - ground.energy_MHz,
                "uncertainty_MHz": 0.01,
                "lower": _selector(ground),
                "upper": _selector(level),
            }
            for level in levels
            if level.N == 1
        ]

    request = {
        "schema": "matrix.lock.global_spectral_fit.v1",
        "datasets": [
            {"system": "main", "observations": lines(first, "main")},
            {"system": "iso", "observations": lines(second, "iso")},
        ],
        "variables": [
            {
                "name": f"{system}-{axis}",
                "scale": 1000.0,
                "lower": 100.0,
                "targets": [{"system": system, "path": f"rotor.{axis}_MHz"}],
            }
            for system in ("main", "iso")
            for axis in ("A", "B", "C")
        ],
    }
    starts = {
        "main": (NativeRotorParameters(9800.0, 6100.0, 3900.0), SpinHyperfineModel()),
        "iso": (NativeRotorParameters(8800.0, 5600.0, 3600.0), SpinHyperfineModel()),
    }
    result = fit_global_assigned_spectra(starts, request)
    schemas = Path(__file__).resolve().parents[1] / "docs/schemas"
    Draft202012Validator(
        json.loads((schemas / "matrix.lock.global_spectral_fit.v1.json").read_text())
    ).validate(request)
    Draft202012Validator(
        json.loads((schemas / "matrix.lock.global_spectral_fit_result.v1.json").read_text())
    ).validate(result)
    assert result["status"] == "converged"
    assert result["metrics"]["system_count"] == 2
    assert result["metrics"]["rank"] == 6
    assert all(item["standard_error"] is not None for item in result["variables"])
    assert all(
        item["calculated_standard_uncertainty_MHz"] is not None for item in result["comparisons"]
    )
    assert result["systems"]["main"]["rotor"]["A_MHz"] == pytest.approx(10_000.0, abs=1e-6)
    assert result["systems"]["iso"]["rotor"]["C_MHz"] == pytest.approx(3_700.0, abs=1e-6)


def test_global_fit_supports_dunham_scaling_theory_covariance_and_validation():
    scale = 10.0 / 11.0
    truths = {
        "main": NativeRotorParameters(10_000.0, 6_000.0, 4_000.0),
        "iso": NativeRotorParameters(9_000.0, 6_000.0 * scale, 3_700.0),
    }

    def lines(parameters):
        solved = solve_spin_hyperfine_rotor(parameters, SpinHyperfineModel(), n_values=(0, 1))
        levels = [level for block in solved.blocks for level in block.levels]
        ground = next(level for level in levels if level.N == 0)
        return [
            {
                "frequency_MHz": level.energy_MHz - ground.energy_MHz,
                "uncertainty_MHz": 0.02,
                "lower": _selector(ground),
                "upper": _selector(level),
            }
            for level in levels
            if level.N == 1
        ]

    main_lines, iso_lines = lines(truths["main"]), lines(truths["iso"])
    request = {
        "schema": "matrix.lock.global_spectral_fit.v1",
        "datasets": [
            {
                "name": "main-correlated",
                "system": "main",
                "role": "training",
                "observations": main_lines,
                "covariance_MHz2": (
                    np.eye(len(main_lines)) * 4.0e-4
                    + (np.ones((len(main_lines), len(main_lines))) - np.eye(len(main_lines)))
                    * 5.0e-5
                ).tolist(),
            },
            {"name": "iso-blind", "system": "iso", "role": "validation", "observations": iso_lines},
        ],
        "fixed_parameters": [
            {
                "name": f"theory-{system}-{axis}",
                "value": getattr(truths[system], f"{axis}_MHz"),
                "targets": [{"system": system, "path": f"rotor.{axis}_MHz"}],
            }
            for system in ("main", "iso")
            for axis in ("A", "C")
        ],
        "variables": [
            {
                "name": "Y01",
                "initial": 5_800.0,
                "scale": 1_000.0,
                "theoretical_prior": {"value": 5_900.0, "sigma": 500.0},
                "targets": [
                    {"system": "main", "path": "rotor.B_MHz"},
                    {
                        "system": "iso",
                        "path": "rotor.B_MHz",
                        "dunham_scaling": {
                            "reference_reduced_mass_u": 10.0,
                            "reduced_mass_u": 11.0,
                            "k": 0,
                            "l": 1,
                        },
                    },
                ],
            }
        ],
    }
    starts = {
        "main": (NativeRotorParameters(9_800.0, 5_800.0, 3_900.0), SpinHyperfineModel()),
        "iso": (NativeRotorParameters(8_800.0, 5_200.0, 3_600.0), SpinHyperfineModel()),
    }
    result = fit_global_assigned_spectra(starts, request)
    assert result["status"] == "converged"
    assert result["variables"][0]["value"] == pytest.approx(6_000.0, abs=2.0e-5)
    assert result["metrics"]["validation_observation_count"] == len(iso_lines)
    assert result["metrics"]["validation_rms_residual_MHz"] < 1.0e-5
    assert result["metrics"]["validation_predictive_coverage"]["within_1_sigma_fraction"] == 1.0
    assert all(row["role"] == "validation" for row in result["comparisons"][len(main_lines) :])
