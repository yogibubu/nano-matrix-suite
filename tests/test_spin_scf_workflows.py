"""Remote-only numerical qualification of spin SCF workflows and sparse response."""

import numpy as np
import pytest

from matrix_gfn2 import SpinPolarizedGFN2Calculator as Calculator

OH = np.array([[0.0, 0, 0], [0.97, 0, 0]])
H2 = np.array([[0.0, 0, 0], [3.0, 0, 0]])


@pytest.mark.parametrize("solver", ["diagonalization", "sparse-eigsh"])
def test_following_instability_finds_lower_stable_solution(solver):
    original = Calculator(("H", "H"), density_solver=solver).evaluate(H2, analyze_stability=True)
    calc = Calculator(("H", "H"), density_solver=solver)
    result = calc.evaluate(H2, follow_instability=True)
    assert original.electronic_quality["stability"]["status"] == "unstable"
    assert result.electronic_quality["stability"]["status"] == "stable"
    assert result.energy_hartree < original.energy_hartree - 0.01
    assert abs(result.spin_populations[0]) > 0.9
    follow = result.electronic_quality["instability_following"]
    assert follow["resolved"] and 1 <= len(follow["trials"]) <= 4
    assert sum(result.spin_populations) == pytest.approx(0.0, abs=1.0e-8)


@pytest.mark.parametrize("solver", ["diagonalization", "sparse-eigsh"])
def test_metric_transport_preserves_broken_spin_branch_and_recalculates_properties(solver):
    calc = Calculator(("H", "H"), density_solver=solver)
    first = calc.evaluate(H2, follow_instability=True)
    moved = H2.copy()
    moved[1, 0] += 0.02
    warm = calc.evaluate(moved)
    assert first.energy_hartree != warm.energy_hartree
    assert warm.spin_populations[0] * first.spin_populations[0] > 0.8
    report = warm.electronic_quality["seed_transport"]
    assert not report["properties_reused"] and report["continuity"] == "retained"
    assert min(report["density_overlap_by_channel"]) > 0.99
    assert sum(warm.spin_populations) == pytest.approx(0.0, abs=1.0e-8)
    distant = moved.copy()
    distant[1, 0] += 0.5
    assert "seed_transport" not in calc.evaluate(distant).electronic_quality


@pytest.mark.parametrize("solver", ["diagonalization", "sparse-eigsh"])
def test_transport_from_persistent_checkpoint_is_only_a_new_geometry_guess(tmp_path, solver):
    path = tmp_path / "source.npz"
    Calculator(("O", "H"), multiplicity=2, density_solver=solver).evaluate(OH, checkpoint_path=path)
    calc = Calculator(("O", "H"), multiplicity=2, density_solver=solver)
    loaded = calc.load_geometry_reference(path)
    assert not loaded["properties_reused"]
    moved = OH.copy()
    moved[1, 0] += 0.01
    warm = calc.evaluate(moved)
    cold = Calculator(("O", "H"), multiplicity=2, density_solver=solver).evaluate(moved)
    assert "seed_transport" in warm.electronic_quality
    assert warm.energy_hartree == pytest.approx(cold.energy_hartree, abs=2.0e-8)
    np.testing.assert_allclose(warm.gradient, cold.gradient, atol=2.0e-7)
    assert sum(warm.spin_populations) == pytest.approx(1.0, abs=1.0e-8)


def test_real_iteration_exhaustion_recovers_at_requested_temperature():
    from matrix_gfn2.spin_scf_control import SpinSCFConvergenceError

    with pytest.raises(SpinSCFConvergenceError):
        Calculator(("O", "H"), multiplicity=2, maximum_scf_iterations=16).evaluate(OH)
    calc = Calculator(("O", "H"), multiplicity=2, maximum_scf_iterations=16)
    result = calc.evaluate(OH, recover_scf=True)
    expected = Calculator(("O", "H"), multiplicity=2).evaluate(OH)
    assert result.energy_hartree == pytest.approx(expected.energy_hartree, abs=1.0e-8)
    assert result.electronic_quality["scf_recovery"]["accepted_temperature_kelvin"] == 300.0
    assert result.electronic_quality["scf_recovery"]["attempts"][0]["converged"] is False
    assert calc.base.temperature_kelvin == 300.0


def test_annealing_supplies_only_a_seed_then_target_temperature_is_converged(monkeypatch):
    calc = Calculator(("O", "H"), multiplicity=2)
    original = calc._evaluate
    calls = []

    def limited(xyz, **kwargs):
        calls.append(calc.base.temperature_kelvin)
        previous = calc.base.maximum_scf_iterations
        if len(calls) <= 2:
            calc.base.maximum_scf_iterations = 2
        try:
            return original(xyz, **kwargs)
        finally:
            calc.base.maximum_scf_iterations = previous

    monkeypatch.setattr(calc, "_evaluate", limited)
    result = calc.evaluate(OH, recover_scf=True)
    recovery = result.electronic_quality["scf_recovery"]
    annealing = [r for r in recovery["attempts"] if r["strategy"] == "annealing_seed"]
    assert annealing and not annealing[0]["accepted_as_result"]
    assert annealing[0]["temperature_kelvin"] == 1200.0
    assert recovery["accepted_temperature_kelvin"] == 300.0
    assert calls == [300.0, 300.0, 300.0]
    expected = Calculator(("O", "H"), multiplicity=2).evaluate(OH)
    np.testing.assert_allclose(result.gradient, expected.gradient, atol=3.0e-7)


def test_recovery_does_not_hide_a_different_solver_error(monkeypatch):
    calc = Calculator(("O", "H"), multiplicity=2)

    def error(*a, **k):
        raise RuntimeError("a physical model certificate failed")

    monkeypatch.setattr(calc, "_evaluate", error)
    with pytest.raises(RuntimeError, match="physical model certificate"):
        calc.evaluate(OH, recover_scf=True)


@pytest.mark.parametrize("temperature", [0.0, 300.0])
@pytest.mark.parametrize("solvent", [None, "water"])
def test_sparse_hvp_never_canonicalizes_dense_ao_matrices(temperature, solvent, monkeypatch):
    from matrix_gfn2.spin_hessian import SpinHessianOperator
    from matrix_gfn2.spin_sparse_response import SparseSpinHessianOperator
    from matrix_gfn2.localized_solver import SparseSymmetricMatrix

    atoms, xyz, options = (
        (("H", "H"), np.array([[0.0, 0, 0], [0.74, 0, 0]]), dict(charge=1, multiplicity=2))
        if temperature == 0
        else (("O", "H"), OH, dict(multiplicity=2))
    )
    options.update(temperature_kelvin=temperature, alpb_solvent=solvent)
    dense = Calculator(atoms, **options)
    dr = dense.evaluate(xyz)
    sparse = Calculator(atoms, density_solver="sparse-eigsh", **options)
    sr = sparse.evaluate(xyz)
    direction = np.array([[0.13, 0.22, -0.17], [0.31, -0.11, 0.07]])
    reference = SpinHessianOperator(dense, xyz, dr).apply(direction)
    with monkeypatch.context() as scoped:
        scoped.setattr(
            SparseSymmetricMatrix, "to_dense", lambda *a: pytest.fail("dense AO conversion")
        )
        scoped.setattr(np.linalg, "eigh", lambda *a, **k: pytest.fail("dense AO diagonalization"))
        operator = SparseSpinHessianOperator(sparse, xyz, sr)
        result = operator.apply(direction)
    np.testing.assert_allclose(result.total, reference.total, atol=3.0e-6)
    assert result.cpscf_residual < 1.0e-9
    assert operator.response_solver == "sparse-AO-canonical-density-matrix-CPSCF"


def test_sparse_multicentre_hvp_includes_dispersion_and_charge_response():
    from matrix_gfn2.spin_hessian import SpinHessianOperator
    from matrix_gfn2.spin_sparse_response import SparseSpinHessianOperator

    atoms = ("C", "H", "H", "H")
    xyz = np.array([[0, 0, 0], [1.06, 0, 0.08], [-0.53, 0.92, -0.03], [-0.48, -0.95, 0.02]])
    d = Calculator(atoms, multiplicity=2)
    dr = d.evaluate(xyz)
    s = Calculator(atoms, multiplicity=2, density_solver="sparse-eigsh")
    sr = s.evaluate(xyz)
    direction = np.array(
        [[0.01, 0.03, 0.02], [0.02, -0.01, 0.02], [-0.02, 0.03, -0.01], [0.02, -0.02, 0.01]]
    )
    expected = SpinHessianOperator(d, xyz, dr).apply(direction)
    actual = SparseSpinHessianOperator(s, xyz, sr).apply(direction)
    np.testing.assert_allclose(actual.total, expected.total, atol=3.0e-6)


def test_sparse_function_derivative_matches_spectral_divided_differences():
    from scipy import sparse
    from matrix_gfn2.spin_sparse_response import SparseOccupationDerivative
    from matrix_gfn2.scc import spin_fermi_occupations, BOLTZMANN_HARTREE_PER_KELVIN

    energies = np.array([-0.4, -0.12, -0.001, 0.001, 0.2, 0.5])
    f = spin_fermi_occupations(energies, 3, multiplicity=4, temperature_kelvin=300.0)[0]
    derivative = SparseOccupationDerivative(
        sparse.diags(energies, format="csr"), 3, 300.0, dict(energies=energies)
    )
    rng = np.random.default_rng(9)
    a = rng.normal(size=(6, 6))
    a = 0.5 * (a + a.T)
    fp = -f * (1 - f) / (300.0 * BOLTZMANN_HARTREE_PER_KELVIN)
    gaps = energies[:, None] - energies[None, :]
    chi = np.divide(
        f[:, None] - f[None, :], gaps, out=np.zeros_like(gaps), where=abs(gaps) > 1.0e-10
    )
    np.fill_diagonal(chi, fp)
    expected = chi * a
    mu = fp @ np.diag(a) / fp.sum()
    expected[np.diag_indices(6)] -= fp * mu
    np.testing.assert_allclose(
        derivative.apply(sparse.csr_matrix(a)).toarray(), expected, atol=2.0e-6
    )


def test_oracle_reuses_spin_executor_between_geometries():
    from matrix_oracle import create_population_workflow

    workflow = create_population_workflow(method="matrix-spgfn2")
    first = workflow.calculate("OH", ("O", "H"), OH, multiplicity=2)
    moved = OH.copy()
    moved[1, 0] += 0.01
    second = workflow.calculate("OH-next", ("O", "H"), moved, multiplicity=2)
    assert first.cache_key != second.cache_key
    assert second.observables.electronic_quality["seed_transport"]["continuity"] == "retained"


def test_oracle_cli_exposes_bounded_spin_recovery(tmp_path):
    from matrix_oracle.cli import main
    from matrix_qm.xtb_population import read_xtb_population_section

    source = tmp_path / "H2.xyz"
    output = tmp_path / "H2.xyzin"
    source.write_text("2\nstretched H2\nH 0 0 0\nH 3 0 0\n")
    main(
        [
            "analyze",
            str(source),
            "-o",
            str(output),
            "--population-method",
            "matrix-spgfn2",
            "--population-follow-instability",
            "--population-recover-scf",
            "--cartesian-symmetrization",
            "retain",
        ]
    )
    population, _ = read_xtb_population_section(output)
    assert population.electronic_quality["instability_following"]["resolved"]
    assert abs(population.spin_populations[0]) > 0.9


def test_sparse_response_refuses_unbudgeted_fill(monkeypatch):
    from scipy import sparse
    from matrix_gfn2 import spin_sparse_response as response

    monkeypatch.setattr(response, "_dense_route_memory_budget_bytes", lambda: 1)
    with pytest.raises(MemoryError, match="memory budget"):
        response.SparseOccupationDerivative(
            sparse.diags([-0.4, -0.1, 0.1, 0.3, 0.5], format="csr"), 2, 0.0
        )


def test_qt_forwards_instability_and_scf_recovery_controls(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication, QMessageBox
    from matrix_gui.project import open_matrix_project
    from matrix_gui.registry import matrix_tool_window
    from matrix_gui.windows import create_tool_window

    app = QApplication.instance() or QApplication([])
    actions = []
    window = create_tool_window(
        matrix_tool_window("oracle"),
        open_matrix_project(workdir=tmp_path / "project"),
        actions.append,
    )
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: pytest.fail(str(args)))
    source = tmp_path / "H2.xyz"
    source.write_text("2\nH2\nH 0 0 0\nH 3 0 0\n")
    window.source.setText(str(source))
    window.output.setText(str(tmp_path / "H2.xyzin"))
    window.population_method.setCurrentText("matrix-spgfn2")
    window.population_follow_instability.setChecked(True)
    window.population_recover_scf.setChecked(True)
    window._import()
    command = actions[0].request.command
    assert "--population-follow-instability" in command and "--population-recover-scf" in command
    window.close()
    app.processEvents()
