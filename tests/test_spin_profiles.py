"""Spin calibration profiles; electronic tests run only on verified Oracle."""

from dataclasses import replace
import numpy as np
import pytest

from matrix_gfn2 import SpinPolarizedGFN2Calculator as Calculator
from matrix_gfn2.spin_profile import SpinParameterProfile

ATOMS = ("Fe", "O", "H", "H", "O", "H", "H")
XYZ = np.array(
    [
        [0, 0, 0],
        [2.1, 0, 0],
        [2.69, 0.759, 0.03],
        [2.69, -0.759, 0],
        [-2.07, 0.06, 0],
        [-2.66, 0.819, -0.02],
        [-2.66, -0.699, 0.04],
    ]
)
PROFILE = SpinParameterProfile("Fe-test", -0.002, -0.004)
OPTIONS = dict(
    charge=2,
    multiplicity=5,
    maximum_scf_iterations=500,
    scf_energy_tolerance_hartree=1.0e-12,
    scf_wavefunction_tolerance_electron=1.0e-10,
)


def test_profile_fingerprint_is_scientific_and_parent_constants_are_pinned():
    from matrix_gfn2.spin_polarized import spin_parameter_profile
    from matrix_gfn2.spin_profile import resolve_spin_profile

    original = spin_parameter_profile()[1]
    assert resolve_spin_profile(PROFILE.to_dict()) == PROFILE
    assert replace(PROFILE, identifier="renamed").fingerprint == PROFILE.fingerprint
    assert replace(PROFILE, dd_offset_hartree=-0.001).fingerprint != PROFILE.fingerprint
    assert spin_parameter_profile()[1] == original
    with pytest.raises(ValueError, match="coupling"):
        SpinParameterProfile("unphysical", 0.1)
    with pytest.raises(ValueError, match="evidence"):
        SpinParameterProfile("unqualified", status="validated")
    payload = PROFILE.to_dict()
    payload["base_spin_parameter_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="atomic constants"):
        resolve_spin_profile(payload)


@pytest.mark.parametrize("parameter", [0, 1])
def test_stationary_analytic_spin_sensitivity_matches_parameter_difference(parameter):
    calc = Calculator(ATOMS, spin_profile=PROFILE, **OPTIONS)
    result = calc.evaluate(XYZ, compute_gradient=False)
    gradient = calc.spin_parameter_gradient(XYZ, result=result)["gradient"]
    # A later calculation must not make sensitivities use another geometry's
    # cached AO metric. Reuse the saved state at its own coordinates.
    if parameter == 0:
        other = XYZ.copy()
        other[1, 0] += 0.03
        calc.evaluate(other, compute_gradient=False)
        np.testing.assert_allclose(
            calc.spin_parameter_gradient(XYZ, result=result)["gradient"], gradient, atol=1e-10
        )
    names = ("dd_offset_hartree", "dd_cn_amplitude_hartree")
    step = 1.0e-5
    energies = []
    for sign in (1, -1):
        profile = replace(
            PROFILE, **{names[parameter]: getattr(PROFILE, names[parameter]) + sign * step}
        )
        state = Calculator(ATOMS, spin_profile=profile, **OPTIONS).evaluate(
            XYZ,
            compute_gradient=False,
            initial_density_matrices=(result.density_alpha, result.density_beta),
        )
        energies.append(state.energy_hartree)
    assert gradient[parameter] == pytest.approx(
        (energies[0] - energies[1]) / (2 * step), abs=2.0e-5
    )


def test_constant_profile_skips_coordination_until_sensitivity(monkeypatch):
    from matrix_gfn2 import calculator
    from matrix_gfn2.spin_profile import SpinCouplingModel

    base = Calculator(ATOMS, **OPTIONS)
    profiled = Calculator(ATOMS, spin_profile="fe-pbe0-tzvp", **OPTIONS)
    original = calculator.gfn2_coordination_sparse
    calls = []

    def track(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(calculator, "gfn2_coordination_sparse", track)
    partition = base.base._partition
    default = SpinCouplingModel(base, XYZ, partition)
    model = SpinCouplingModel(profiled, XYZ, partition)
    assert not calls
    for indices, _ in model.blocks:
        assert np.all(np.diff(indices) > 0)
    actual = model.blocks[0][1] - default.blocks[0][1]
    expected = np.zeros_like(actual)
    local_d = np.flatnonzero(model.blocks[0][0] == model.dd_shell[0])[0]
    expected[local_d, local_d] = profiled.spin_profile.dd_offset_hartree
    np.testing.assert_allclose(actual, expected, atol=1e-15)
    gradient = model.parameter_gradient(np.ones(partition.nshells))
    assert gradient[0] == .5 and 0 < gradient[1] < .5
    assert len(calls) == 1


@pytest.mark.parametrize("solvent", [None, "water"])
def test_coordinate_profile_gradient_and_complete_hvp_are_analytic(solvent):
    from matrix_gfn2.spin_hessian import SpinHessianOperator

    options = dict(OPTIONS, alpb_solvent=solvent)
    calc = Calculator(ATOMS, spin_profile=PROFILE, **options)
    reference = calc.evaluate(XYZ)
    direction = np.sin(np.arange(XYZ.size) + 1).reshape(XYZ.shape)
    direction /= np.linalg.norm(direction)
    product = SpinHessianOperator(calc, XYZ, reference).apply(direction)
    step = 2.0e-4
    displaced = [
        Calculator(ATOMS, spin_profile=PROFILE, **options).evaluate(
            XYZ + sign * step * 0.529177210903 * direction
        )
        for sign in (1, -1)
    ]
    assert (displaced[0].energy_hartree - displaced[1].energy_hartree) / (
        2 * step
    ) == pytest.approx(float(np.sum(reference.gradient * direction)), abs=3.0e-6)
    np.testing.assert_allclose(
        product.total, (displaced[0].gradient - displaced[1].gradient) / (2 * step), atol=4.0e-6
    )


@pytest.mark.parametrize("solvent", [None, "water"])
def test_profile_sparse_gradient_hvp_and_provenance_match_dense(solvent, monkeypatch):
    from matrix_gfn2.spin_hessian import SpinHessianOperator
    from matrix_gfn2.spin_sparse_response import SparseSpinHessianOperator
    from matrix_gfn2.localized_solver import SparseSymmetricMatrix

    options = dict(OPTIONS, alpb_solvent=solvent)
    dense = Calculator(ATOMS, spin_profile=PROFILE, **options)
    d = dense.evaluate(XYZ)
    sparse = Calculator(ATOMS, spin_profile=PROFILE, density_solver="sparse-eigsh", **options)
    direction = np.sin(np.arange(XYZ.size) + 1).reshape(XYZ.shape)
    direction /= np.linalg.norm(direction)
    expected = SpinHessianOperator(dense, XYZ, d).apply(direction)
    with monkeypatch.context() as scoped:
        scoped.setattr(
            SparseSymmetricMatrix, "to_dense", lambda *a: pytest.fail("AO densification")
        )
        s = sparse.evaluate(XYZ)
        actual = SparseSpinHessianOperator(sparse, XYZ, s).apply(direction)
    assert s.spin_parameter_sha256 == d.spin_parameter_sha256 == PROFILE.fingerprint
    assert s.energy_hartree == pytest.approx(d.energy_hartree, abs=2.0e-8)
    np.testing.assert_allclose(s.gradient, d.gradient, atol=2.0e-6)
    np.testing.assert_allclose(actual.total, expected.total, atol=4.0e-6)
    np.testing.assert_allclose(
        sparse.spin_parameter_gradient(XYZ, result=s)["gradient"],
        dense.spin_parameter_gradient(XYZ, result=d)["gradient"],
        atol=2.0e-6,
    )


def test_generic_mermin_stability_preconditioning_preserves_inertia():
    from matrix_gfn2.spin_quality import collinear_stability, fixed_count_spin_stability
    from matrix_gfn2.spin_hessian import SpinHessianOperator

    xyz = np.array([[0, 0, 0], [3.0, 0, 0]])
    c = Calculator(("H", "H"))
    r = c.evaluate(xyz)
    ordinary = collinear_stability(c, xyz, r)
    op = SpinHessianOperator(c, xyz, r)
    preconditioned = fixed_count_spin_stability(
        op.result, op.kernel, 300.0, kinetic_preconditioner=True
    )
    assert ordinary["status"] == preconditioned["status"] == "unstable"
    assert preconditioned["lowest_preconditioned_curvature"] < 0
    assert preconditioned["mode_curvature_hartree"] < 0
    assert "lowest_curvature_hartree" not in preconditioned


def test_oracle_profile_fingerprint_separates_default_and_calibrated_requests():
    from matrix_oracle import create_population_workflow

    default = create_population_workflow(method="matrix-spgfn2")
    fitted = create_population_workflow(
        method="matrix-spgfn2", calculator_options={"spin_profile": PROFILE.to_dict()}
    )
    base = default.backend.population_request(
        accuracy_level="XTB", basis=None, atomic_numbers=(26,)
    )
    request = fitted.backend.population_request(
        accuracy_level="XTB", basis=None, atomic_numbers=(26,)
    )
    assert request["spin_parameter_sha256"] == PROFILE.fingerprint
    assert base["spin_parameter_sha256"] != request["spin_parameter_sha256"]


def test_gui_profile_selection_reaches_cli_and_requires_spin_backend(tmp_path):
    import json
    from matrix_gui.actions import oracle_import_action
    from matrix_gui.project import open_matrix_project
    from matrix_oracle import analyze_structure
    from matrix_oracle.cli import build_parser

    source = tmp_path / "hydrogen.xyz"
    source.write_text("2\nH2\nH 0 0 0\nH .74 0 0\n")
    profile = tmp_path / "spin-profile.json"
    profile.write_text(json.dumps(PROFILE.to_dict()))
    output = tmp_path / "hydrogen.xyzin"
    project = open_matrix_project(workdir=tmp_path / "project")
    command = oracle_import_action(
        project, source, output, population_method="matrix-spgfn2",
        population_spin_profile=profile,
    ).request.command
    parsed = build_parser().parse_args(command[3:])
    assert parsed.population_spin_profile == profile
    assert parsed.population_method == "matrix-spgfn2"
    with pytest.raises(ValueError, match="spin profile requires matrix-spgfn2"):
        analyze_structure(source, output, population_method="pbe0", population_spin_profile=profile)


def test_bundled_profile_reaches_native_and_oracle_calculations(tmp_path, monkeypatch):
    from pathlib import Path

    from matrix_gfn2.spin_profile import resolve_spin_profile
    from matrix_gui.project import open_matrix_project
    from matrix_gui.registry import matrix_tool_window
    from matrix_gui.windows import create_tool_window
    from matrix_oracle.cli import main
    from matrix_qm.xtb_population import read_xtb_population_section
    from PySide6.QtWidgets import QApplication, QMessageBox

    name = "fe-pbe0-tzvp"
    profile = resolve_spin_profile(name)
    evidence = (
        Path(__file__).resolve().parents[1]
        / "docs/reports/oracle_spin_calibration_20261126/spin-adapted-validation/profile.json"
    )
    assert profile == resolve_spin_profile(evidence)
    assert profile.status == "validated"
    baseline = Calculator(ATOMS, **OPTIONS).evaluate(XYZ, compute_gradient=False)
    selected = Calculator(ATOMS, spin_profile=name, **OPTIONS).evaluate(XYZ, compute_gradient=False)
    assert selected.spin_parameter_sha256 == profile.fingerprint
    assert baseline.spin_parameter_sha256 != selected.spin_parameter_sha256
    assert selected.energy_hartree < baseline.energy_hartree - 1e-3

    app = QApplication.instance() or QApplication([])
    actions = []
    window = create_tool_window(
        matrix_tool_window("oracle"), open_matrix_project(workdir=tmp_path / "project"), actions.append
    )
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: pytest.fail(str(args)))
    source = tmp_path / "hydrogen.xyz"
    source.write_text("2\nH2\nH 0 0 0\nH .74 0 0\n")
    output = tmp_path / "hydrogen.xyzin"
    window.source.setText(str(source))
    window.output.setText(str(output))
    assert window._selected_spin_profile() is None
    window.population_method.setCurrentText("matrix-spgfn2")
    assert window.population_spin_profile.findText(name) >= 0
    window.population_spin_profile.setCurrentText(name)
    window._import()
    main(list(actions[0].request.command[3:]))
    population, _ = read_xtb_population_section(output)
    assert population.spin_parameter_sha256 == profile.fingerprint
    window.close()
    app.processEvents()


@pytest.mark.parametrize("distance", [0.74, 3.0])
def test_pbe0_reference_stability_matches_independent_energy_curvature(distance):
    from types import SimpleNamespace
    from pyscf import dft, gto, lib
    from matrix_gfn2.spin_quality import fixed_count_spin_stability

    lib.num_threads(1)
    mol = gto.M(atom=[("H", (0, 0, 0)), ("H", (distance, 0, 0))], basis="def2-svp", verbose=0)
    mf = dft.UKS(mol).density_fit()
    mf.xc = "PBE0"
    mf.grids.level = 2
    mf.conv_tol = 1.0e-11
    mf.kernel()
    state = SimpleNamespace(
        coefficients_alpha=mf.mo_coeff[0],
        coefficients_beta=mf.mo_coeff[1],
        orbital_energies_alpha=mf.mo_energy[0],
        orbital_energies_beta=mf.mo_energy[1],
        alpha_occupations=mf.mo_occ[0],
        beta_occupations=mf.mo_occ[1],
    )
    shared, seed = fixed_count_spin_stability(
        state, mf.gen_response(hermi=1), 0.0, kinetic_preconditioner=True, return_mode=True
    )
    energy = mf.energy_tot(dm=mf.make_rdm1())
    step = 0.001
    plus, minus = [mf.energy_tot(dm=np.array(seed(sign * step))) for sign in (1, -1)]
    curvature = plus + minus - 2 * energy
    # An actual energy lowering tests the negative mode even when an external
    # Davidson initialization misses its antisymmetric spin combination.
    assert (curvature > 0) == (shared["status"] == "stable")
    assert abs(curvature) > 1.0e-9
    # UKS eigenvectors have independently chosen signs in each spin channel;
    # choose one common orbital gauge before projecting the singlet tangent.
    singlet_state = SimpleNamespace(
        coefficients_alpha=state.coefficients_alpha,
        coefficients_beta=state.coefficients_alpha,
        orbital_energies_alpha=state.orbital_energies_alpha,
        orbital_energies_beta=state.orbital_energies_alpha,
        alpha_occupations=state.alpha_occupations,
        beta_occupations=state.alpha_occupations,
    )
    restricted, singlet_seed = fixed_count_spin_stability(
        singlet_state, mf.gen_response(hermi=1), 0.0,
        kinetic_preconditioner=True, return_mode=True, restricted_singlet=True,
    )
    assert restricted["status"] == "stable"
    assert restricted["sector"] == "restricted-singlet"
    plus, minus = [np.array(singlet_seed(sign * step)) for sign in (1, -1)]
    np.testing.assert_allclose(plus[0], plus[1], atol=1e-12)
    assert mf.energy_tot(dm=plus) + mf.energy_tot(dm=minus) - 2 * energy > 1e-9


def test_pbe0_reference_driver_saves_and_reuses_verified_results(tmp_path, monkeypatch):
    from benchmarks.oracle_spin.pbe0_references import one_reference
    from pyscf import dft

    case = dict(
        name="H2-reference-control",
        split="test",
        atoms=["H", "H"],
        coordinates_angstrom=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
        charge=0,
        multiplicities=[1, 3],
    )
    settings = dict(
        threads=1, memory_mb=512, basis="def2-svp", grid_level=1, temperature_kelvin=300.0
    )
    task = (case, 1, settings, str(tmp_path))
    first = one_reference(task)
    assert first["reference_qualified"]
    assert first["selected"]["stability"]["sector"] == "restricted-singlet"
    assert first["selected"]["thermal_occupation_variance"] >= 0.0
    assert list(tmp_path.glob("*.stability-*.json"))
    # Resume a completed density through a legacy unrestricted checkpoint.
    # Its summed density must be usable without incompatible UHF array tags.
    from pyscf.scf import chkfile

    checkpoint = tmp_path / (case["name"] + "-m1.chk")
    mol, saved = chkfile.load_scf(str(checkpoint))
    chkfile.dump_scf(
        mol, str(checkpoint), saved["e_tot"],
        np.array([saved["mo_energy"], saved["mo_energy"]]),
        np.array([saved["mo_coeff"], saved["mo_coeff"]]),
        np.array([saved["mo_occ"], saved["mo_occ"]]) / 2.0,
    )
    (tmp_path / (case["name"] + "-m1.json")).rename(tmp_path / "initial-rks-result.json")
    first = one_reference(task)
    assert first["reference_qualified"]
    assert first["resumed_stationary_without_scf"]
    monkeypatch.setattr(
        dft, "RKS", lambda *a, **k: pytest.fail("completed PBE0 reference restarted")
    )
    assert one_reference(task) == first
    changed = dict(case, coordinates_angstrom=[[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]])
    with pytest.raises(ValueError, match="incompatible PBE0 reference"):
        one_reference((changed, 1, settings, str(tmp_path)))
