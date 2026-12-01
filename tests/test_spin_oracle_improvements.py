"""Spin improvements: all electronic cases execute on a verified compute host."""

from types import SimpleNamespace
import numpy as np
import pytest

from matrix_gfn2 import SpinPolarizedGFN2Calculator as Calculator

OH = np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]])
H2 = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])


def test_delocalized_fragment_radicals_and_noise():
    from matrix_oracle.capture_electronic_sites import perceive_capture_electronic_sites

    topology = SimpleNamespace(
        natoms=20,
        atomic_numbers=(6,) * 20,
        bonds=(),
        fragments=[SimpleNamespace(atoms=tuple(range(1, 21)), fragment_id=1)],
    )
    sites = perceive_capture_electronic_sites(topology, np.zeros((20, 3)), spin=np.full(20, 0.05))
    assert {s.atom for s in sites} == set(range(1, 21))
    assert all(s.evidence == "saved delocalized fragment spin population" for s in sites)
    assert not perceive_capture_electronic_sites(
        topology, np.zeros((20, 3)), spin=np.full(20, 1.0e-6)
    )
    spin = np.zeros(20)
    spin[7] = 1.0
    localized = perceive_capture_electronic_sites(topology, np.zeros((20, 3)), spin=spin)
    assert [(s.atom, s.evidence) for s in localized] == [(8, "saved atomic spin population")]


@pytest.mark.parametrize(
    "solver,temp", [("diagonalization", 300.0), ("sparse-eigsh", 300.0), ("sparse-sp2", 0.0)]
)
def test_checkpoint_completed_result_and_property_upgrade(tmp_path, monkeypatch, solver, temp):
    atoms, xyz, charge = (("H", "H"), H2, 1) if solver == "sparse-sp2" else (("O", "H"), OH, 0)
    options = dict(multiplicity=2, charge=charge, density_solver=solver, temperature_kelvin=temp)
    path = tmp_path / "spin.npz"
    first = Calculator(atoms, **options).evaluate(xyz, compute_gradient=False, checkpoint_path=path)
    restored = Calculator(atoms, **options)
    from matrix_gfn2 import scc

    with monkeypatch.context() as scoped:
        scoped.setattr(
            restored, "_evaluate", lambda *a, **k: pytest.fail("completed SCF restarted")
        )
        cached = restored.evaluate(xyz, compute_gradient=False, checkpoint_path=path)
    assert cached.energy_hartree == first.energy_hartree
    # The converged densities/projectors supply new properties without SCF.
    with monkeypatch.context() as scoped:
        scoped.setattr(
            scc,
            "solve_generalized_symmetric",
            lambda *a, **k: pytest.fail("property upgrade reran SCF"),
        )
        upgraded = restored.evaluate(xyz, checkpoint_path=path)
    assert upgraded.iterations == first.iterations
    reference = Calculator(atoms, **options).evaluate(xyz)
    np.testing.assert_allclose(upgraded.gradient, reference.gradient, atol=2.0e-8)
    with pytest.raises(ValueError, match="identity"):
        restored.evaluate(xyz + 0.01, checkpoint_path=path)
    assert path.stat().st_size < 100_000


@pytest.mark.parametrize("solver,temp", [("diagonalization", 300.0), ("sparse-eigsh", 300.0)])
def test_interrupted_scf_resumes_saved_iteration(tmp_path, monkeypatch, solver, temp):
    from matrix_gfn2.spin_checkpoint import SpinCheckpoint

    path = tmp_path / "interrupted.npz"
    original = SpinCheckpoint.save

    class Interruption(Exception):
        pass

    def interrupt(self, state):
        original(self, state)
        if state.get("iteration") == 3 and not state.get("stationary"):
            raise Interruption()

    options = dict(multiplicity=2, density_solver=solver, temperature_kelvin=temp)
    with monkeypatch.context() as scoped:
        scoped.setattr(SpinCheckpoint, "save", interrupt)
        with pytest.raises(Interruption):
            Calculator(("O", "H"), **options).evaluate(OH, checkpoint_path=path)
    iterations = []

    def record(self, state):
        iterations.append(
            state.get("iteration", state.get("result").iterations if "result" in state else 0)
        )
        original(self, state)

    with monkeypatch.context() as scoped:
        scoped.setattr(SpinCheckpoint, "save", record)
        resumed = Calculator(("O", "H"), **options).evaluate(OH, checkpoint_path=path)
    assert min(iterations) >= 4
    direct = Calculator(("O", "H"), **options).evaluate(OH)
    assert resumed.energy_hartree == pytest.approx(direct.energy_hartree, abs=1.0e-8)


@pytest.mark.parametrize("solvent", [None, "water"])
@pytest.mark.parametrize(
    "charge,mult,atoms,xyz,temp",
    [
        (0, 2, ("O", "H"), OH, 300.0),
        (0, 2, ("O", "H"), OH, 2000.0),
        (-1, 1, ("O", "H"), OH, 300.0),
        (1, 2, ("H", "H"), H2, 300.0),
    ],
)
def test_finite_temperature_sparse_free_energy_gradient_counts(
    solvent, charge, mult, atoms, xyz, temp, monkeypatch
):
    from matrix_gfn2.localized_solver import SparseSymmetricMatrix

    options = dict(charge=charge, multiplicity=mult, temperature_kelvin=temp, alpb_solvent=solvent)
    dense = Calculator(atoms, **options).evaluate(xyz)
    with monkeypatch.context() as scoped:
        scoped.setattr(
            SparseSymmetricMatrix, "to_dense", lambda *a: pytest.fail("sparse AO densification")
        )
        sparse = Calculator(atoms, density_solver="sparse-eigsh", **options).evaluate(xyz)
    assert sparse.energy_hartree == pytest.approx(dense.energy_hartree, abs=3.0e-8)
    np.testing.assert_allclose(sparse.charges_electron, dense.charges_electron, atol=2.0e-7)
    np.testing.assert_allclose(sparse.spin_populations, dense.spin_populations, atol=2.0e-7)
    np.testing.assert_allclose(sparse.gradient, dense.gradient, atol=2.0e-7)
    assert sum(sparse.charges_electron) == pytest.approx(charge, abs=1.0e-7)
    assert sum(sparse.spin_populations) == pytest.approx(mult - 1, abs=1.0e-7)
    assert all(c["omitted_occupation_bound"] <= 1.0e-12 for c in sparse.channel_spectra)
    assert sparse.electronic_quality["energy_kind"] == "Mermin_free_energy"


@pytest.mark.parametrize("solver", ["diagonalization", "sparse-eigsh"])
@pytest.mark.parametrize("solvent", [None, "water"])
def test_direct_hvp_avoids_cartesian_derivative_tensor(solver, solvent, monkeypatch):
    from matrix_gfn2.spin_hessian import SpinHessianOperator

    calc = Calculator(("O", "H"), multiplicity=2, density_solver=solver, alpb_solvent=solvent)
    result = calc.evaluate(OH)
    direction = np.array([[0.13, 0.22, -0.17], [0.31, -0.11, 0.07]])
    direction /= np.linalg.norm(direction)
    with monkeypatch.context() as scoped:
        scoped.setattr(
            calc.base,
            "ground_state_derivative_matrices",
            lambda *a: pytest.fail("full derivative tensor"),
        )
        product = SpinHessianOperator(calc, OH, result).apply(direction)
    step = 2.0e-4
    plus = Calculator(("O", "H"), multiplicity=2, alpb_solvent=solvent).evaluate(
        OH + 0.529177210903 * step * direction
    )
    minus = Calculator(("O", "H"), multiplicity=2, alpb_solvent=solvent).evaluate(
        OH - 0.529177210903 * step * direction
    )
    np.testing.assert_allclose(
        product.total, (plus.gradient - minus.gradient) / (2 * step), atol=3.0e-6
    )
    assert product.cpscf_residual < 1.0e-9


def test_hessian_checkpoint_skips_completed_columns(tmp_path, monkeypatch):
    from matrix_gfn2.spin_hessian import SpinHessianOperator, analytic_spin_hessian

    calc = Calculator(("H", "H"), charge=1, multiplicity=2)
    result = calc.evaluate(H2)
    original = SpinHessianOperator.apply
    calls = []

    class Interruption(Exception):
        pass

    def interrupt(self, direction):
        calls.append(direction.copy())
        if len(calls) == 3:
            raise Interruption()
        return original(self, direction)

    path = tmp_path / "response.npz"
    with monkeypatch.context() as scoped:
        scoped.setattr(SpinHessianOperator, "apply", interrupt)
        with pytest.raises(Interruption):
            analytic_spin_hessian(calc, H2, result, checkpoint_path=path)
    calls.clear()

    def record(self, direction):
        calls.append(direction.copy())
        return original(self, direction)

    with monkeypatch.context() as scoped:
        scoped.setattr(SpinHessianOperator, "apply", record)
        resumed = analytic_spin_hessian(calc, H2, result, checkpoint_path=path)
    assert len(calls) == 4
    expected = analytic_spin_hessian(calc, H2, result)
    np.testing.assert_allclose(
        resumed.hessian_hartree_per_bohr2, expected.hessian_hartree_per_bohr2, atol=1.0e-12
    )
    with monkeypatch.context() as scoped:
        scoped.setattr(
            SpinHessianOperator, "apply", lambda *a: pytest.fail("completed response restarted")
        )
        analytic_spin_hessian(calc, H2, result, checkpoint_path=path)


def test_local_stability_detects_unstable_symmetric_stretched_hydrogen():
    stretched = H2.copy()
    stretched[1, 0] = 3.0
    symmetric = Calculator(("H", "H")).evaluate(stretched, analyze_stability=True)
    assert symmetric.converged
    assert symmetric.electronic_quality["stability"]["status"] == "unstable"
    assert symmetric.electronic_quality["stability"]["lowest_curvature_hartree"] < 0.0
    broken = Calculator(("H", "H")).evaluate(
        stretched,
        analyze_stability=True,
        initial_density_matrices=(np.diag([1.0, 0.0]), np.diag([0.0, 1.0])),
    )
    assert broken.electronic_quality["stability"]["status"] == "stable"
    equilibrium = Calculator(("H", "H")).evaluate(H2, analyze_stability=True)
    assert equilibrium.electronic_quality["stability"]["status"] == "stable"


def test_explicit_spin_sector_comparison_and_resume(tmp_path, monkeypatch):
    calc = Calculator(("H", "H"))
    scan = calc.compare_multiplicities(H2, (1, 3), checkpoint_directory=tmp_path)
    assert scan["ordering_complete"]
    assert scan["states"][0]["relative_energy_hartree"] == 0.0
    assert scan["states"][1]["relative_energy_hartree"] > 0.0
    with monkeypatch.context() as scoped:
        scoped.setattr(
            Calculator, "_evaluate", lambda *a, **k: pytest.fail("spin sector restarted")
        )
        assert calc.compare_multiplicities(H2, (1, 3), checkpoint_directory=tmp_path) == scan
    with pytest.raises(ValueError, match="allowed multiplicities"):
        calc.compare_multiplicities(H2, (1, 2), checkpoint_directory=tmp_path)


def test_oracle_quality_roundtrip_and_persistent_checkpoint(tmp_path):
    from matrix_oracle import create_population_workflow
    from matrix_qm.xtb_population import xtb_population_from_dict

    workflow = create_population_workflow(
        method="matrix-spgfn2", cache_directory=tmp_path, analyze_stability=True
    )
    calculation = workflow.calculate("OH", ("O", "H"), OH, multiplicity=2)
    quality = calculation.observables.electronic_quality
    assert any(c["fractional_orbitals"] > 0 for c in quality["channels"])
    assert quality["stability"]["status"] in {"stable", "unstable", "inconclusive"}
    assert quality["stability"]["status"] != "not_checked"
    assert xtb_population_from_dict(calculation.observables.to_dict()).electronic_quality == quality
    restored = create_population_workflow(
        method="matrix-spgfn2", cache_directory=tmp_path, analyze_stability=True
    ).calculate("OH2", ("O", "H"), OH, multiplicity=2)
    assert restored.observables.electronic_quality == quality
    assert len(list((tmp_path / "spin-checkpoints").glob("*.npz"))) == 1


def test_adaptive_sparse_fermi_tail_and_memory_certificate(monkeypatch):
    from matrix_gfn2.localized_solver import SparseSymmetricMatrix
    from matrix_gfn2.spin_fermi_sparse import sparse_fermi_projector
    from matrix_gfn2 import spin_fermi_sparse
    from matrix_gfn2.scc import spin_fermi_occupations

    size = 64
    spectrum = np.linspace(-0.2, 0.4, size)
    matrix = SparseSymmetricMatrix(size, np.arange(size), np.arange(size), spectrum)
    domains = SimpleNamespace(allowed_pair_arrays=lambda: np.tril_indices(size))
    projector, certificate = sparse_fermi_projector(matrix, domains, 3, 1200.0)
    exact = spin_fermi_occupations(spectrum, 3, multiplicity=4, temperature_kelvin=1200.0)[0]
    np.testing.assert_allclose(np.diag(projector.to_dense()), exact, atol=2.0e-12)
    assert certificate["omitted_occupation_bound"] <= 1.0e-12
    assert (
        7 < certificate["ritz_vectors"] < size
    )  # Both window growth and a certified omitted tail.
    with monkeypatch.context() as scoped:
        scoped.setattr(spin_fermi_sparse, "_dense_route_memory_budget_bytes", lambda: 1)
        with pytest.raises(MemoryError, match="Ritz workspace"):
            sparse_fermi_projector(matrix, domains, 3, 1200.0)


def test_spin_checkpoint_integrity_and_explicit_seed_identity(tmp_path, monkeypatch):
    path = tmp_path / "broken.npz"
    stretched = H2.copy()
    stretched[1, 0] = 3.0
    seed = (np.diag([1.0, 0.0]), np.diag([0.0, 1.0]))
    original = Calculator(("H", "H")).evaluate(
        stretched, initial_density_matrices=seed, checkpoint_path=path
    )
    with monkeypatch.context() as scoped:
        scoped.setattr(
            Calculator, "_evaluate", lambda *a, **k: pytest.fail("broken state restarted")
        )
        restored = Calculator(("H", "H")).evaluate(
            stretched, initial_density_matrices=seed, checkpoint_path=path
        )
        assert restored.energy_hartree == original.energy_hartree
    with pytest.raises(ValueError, match="identity"):
        Calculator(("H", "H")).evaluate(stretched, checkpoint_path=path)
    with np.load(path, allow_pickle=False) as archive:
        payload = {k: archive[k].copy() for k in archive.files}
    key = next(k for k in payload if k != "metadata" and payload[k].dtype.kind == "f")
    payload[key].flat[0] += 0.1
    np.savez_compressed(path, **payload)
    with pytest.raises(ValueError, match="checksum"):
        Calculator(("H", "H")).evaluate(
            stretched, initial_density_matrices=seed, checkpoint_path=path
        )


def test_auto_routes_large_finite_temperature_to_sparse_eigsh():
    from dataclasses import replace

    calc = Calculator(("O", "H"), multiplicity=2)
    calc.base.solver_policy = replace(calc.base.solver_policy, sparse_sp2_min_orbitals=1)
    result = calc.evaluate(OH, compute_gradient=False)
    assert result.density_solver == "unrestricted-sparse-eigsh"
    assert result.electronic_quality["temperature_kelvin"] == 300.0


@pytest.mark.parametrize("distance", [0.74, 3.0])
def test_stability_curvature_matches_independent_orbital_rotation(distance):
    from matrix_gfn2.external_dense_scf import prepare_native_dense_scf_function
    from matrix_gfn2.spin_polarized import shell_spin_coupling, spin_energy_and_potential
    from matrix_gfn2.scc import shell_charges

    xyz = H2.copy()
    xyz[1, 0] = distance
    calc = Calculator(("H", "H"), temperature_kelvin=0.0)
    result = calc.evaluate(xyz, analyze_stability=True)
    _, overlap, _, partition, functional = prepare_native_dense_scf_function(
        calc.base, xyz, complete_energy=True
    )
    blocks = shell_spin_coupling(calc.atomic_numbers, calc.parameters, partition)

    def energy(angle):
        densities = []
        for sign, c in ((1, result.coefficients_alpha), (-1, result.coefficients_beta)):
            occupied = c[:, 0] * np.cos(angle) + sign * c[:, 1] * np.sin(angle)
            densities.append(np.outer(occupied, occupied))
        magnetization = shell_charges(densities[1], overlap, partition) - shell_charges(
            densities[0], overlap, partition
        )
        return (
            functional(densities[0] + densities[1])[1]
            + spin_energy_and_potential(magnetization, blocks)[0]
        )

    step = 2.0e-4
    # Two channels each have Frobenius tangent norm sqrt(2): total norm squared 4.
    numerical = (energy(step) + energy(-step) - 2 * energy(0.0)) / (4 * step**2)
    assert result.electronic_quality["stability"]["lowest_curvature_hartree"] == pytest.approx(
        numerical, abs=2.0e-7
    )


def test_cli_stability_and_checkpoint_directory(tmp_path):
    from matrix_oracle.cli import main
    from matrix_qm.xtb_population import read_xtb_population_section

    source, output = tmp_path / "OH.xyz", tmp_path / "OH.xyzin"
    source.write_text("2\nOH\nO 0 0 0\nH .97 0 0\n")
    checkpoints = tmp_path / "checkpoints"
    main(
        [
            "analyze",
            str(source),
            "-o",
            str(output),
            "--population-method",
            "matrix-spgfn2",
            "--multiplicity",
            "2",
            "--population-density-solver",
            "sparse-eigsh",
            "--population-stability",
            "--population-checkpoint-directory",
            str(checkpoints),
            "--cartesian-symmetrization",
            "retain",
        ]
    )
    population, _ = read_xtb_population_section(output)
    assert population.electronic_quality["stability"]["status"] != "not_checked"
    assert len(list(checkpoints.glob("*.npz"))) == 1


def test_gui_forwards_spin_diagnostics_and_checkpoint_directory(tmp_path, monkeypatch):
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
    source = tmp_path / "OH.xyz"
    source.write_text("2\nOH\nO 0 0 0\nH .97 0 0\n")
    window.source.setText(str(source))
    window.output.setText(str(tmp_path / "OH.xyzin"))
    window.population_method.setCurrentText("matrix-spgfn2")
    window.population_multiplicity.setText("2")
    window.population_stability.setChecked(True)
    window.population_checkpoint_directory.setText(str(tmp_path / "spin"))
    window._import()
    command = actions[0].request.command
    assert "--population-stability" in command
    assert command[command.index("--population-checkpoint-directory") + 1] == str(tmp_path / "spin")
    window.close()
    app.processEvents()


def test_oracle_rejects_spin_diagnostics_without_spin_method(tmp_path):
    from matrix_oracle import analyze_structure

    source = tmp_path / "H2.xyz"
    source.write_text("2\nH2\nH 0 0 0\nH .74 0 0\n")
    with pytest.raises(ValueError, match="matrix-spgfn2"):
        analyze_structure(source, tmp_path / "out.xyzin", population_stability=True)


def test_sparse_entropy_accepts_independent_channel_window_lengths():
    from matrix_gfn2.spin_sparse import _channel_entropy
    from matrix_gfn2.scc import electronic_entropy_energy

    alpha, beta = np.array([1.0, 0.7, 0.3]), np.array([1.0, 0.9, 0.1, 1.0e-5, 1.0e-7])
    spectra = {0: dict(occupations=alpha), 1: dict(occupations=beta)}
    actual = _channel_entropy(spectra, 300.0)
    expected = electronic_entropy_energy(np.pad(alpha, (0, 2)), beta, 300.0)
    assert actual == pytest.approx(expected, abs=1.0e-16)
    np.testing.assert_array_equal(spectra[0]["occupations"], alpha)
    assert _channel_entropy({}, 0.0) == 0.0


def test_requesting_stability_reuses_oracle_stationary_checkpoint(tmp_path, monkeypatch):
    from matrix_oracle import create_population_workflow

    first = create_population_workflow(method="matrix-spgfn2", cache_directory=tmp_path).calculate(
        "OH", ("O", "H"), OH, multiplicity=2
    )
    assert first.observables.electronic_quality["stability"]["status"] == "not_checked"
    with monkeypatch.context() as scoped:
        scoped.setattr(
            Calculator, "_evaluate", lambda *a, **k: pytest.fail("diagnostics repeated SCF")
        )
        qualified = create_population_workflow(
            method="matrix-spgfn2", cache_directory=tmp_path, analyze_stability=True
        ).calculate("OH", ("O", "H"), OH, multiplicity=2)
    assert qualified.observables.electronic_quality["stability"]["status"] != "not_checked"
    assert first.cache_key != qualified.cache_key
    assert len(list((tmp_path / "spin-checkpoints").glob("*.npz"))) == 1
