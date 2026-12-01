from __future__ import annotations

import numpy as np
import pytest


def _mps_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.backends.mps.is_built() and torch.backends.mps.is_available())


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS is unavailable")
def test_matrix_gfn2_explicit_mps_fp32_preserves_ground_state(monkeypatch) -> None:
    from matrix_gfn2 import GFN2Calculator
    from matrix_gfn2 import mixed_precision_square

    atoms = ("O", "H", "H")
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.758602, 0.0, 0.504284),
         (-0.758602, 0.0, 0.504284)),
        dtype=float,
    )
    reference = GFN2Calculator(
        atoms, density_solver="diagonalization", diagonalizer_backend="numpy",
        scf_energy_tolerance_hartree=1e-10, scf_mixer_tolerance=1e-8,
    ).evaluate(coordinates)
    monkeypatch.setenv("MATRIX_GFN2_DEVICE", "mps")
    accelerated = GFN2Calculator(
        atoms, density_solver="diagonalization", diagonalizer_backend="numpy",
        scf_energy_tolerance_hartree=1e-10, scf_mixer_tolerance=1e-8,
    ).evaluate(coordinates)

    assert accelerated.energy_hartree == pytest.approx(
        reference.energy_hartree, abs=2.0e-5
    )
    np.testing.assert_allclose(
        accelerated.gradient_hartree_per_bohr,
        reference.gradient_hartree_per_bohr,
        atol=5.0e-7,
        rtol=0.0,
    )
    assert accelerated.telemetry is not None
    execution = accelerated.telemetry.accelerator_execution
    assert execution["actual"] == "torch-mps"
    assert execution["accepted_predictor"], execution
    assert execution["sp2_products"] > 0
    assert execution["fock_evaluations"] > 0
    assert execution["host_array_downloads"] == 1
    matrix = np.asarray(((1.0, 0.2), (0.2, 0.7)), dtype=float)
    product = mixed_precision_square(matrix, backend="torch-mps")
    np.testing.assert_allclose(product, matrix @ matrix, atol=2.0e-6, rtol=0.0)


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS is unavailable")
@pytest.mark.parametrize("molecule", ("water", "tiopronin", "separated-waters"))
def test_mps_fock_matches_native_density_derivative(monkeypatch, molecule):
    from pathlib import Path
    from matrix_gfn2 import GFN2Calculator
    from matrix_gfn2.resident_mps import ResidentSCC

    atoms = ("O", "H", "H")
    xyz = np.asarray(((0, 0, 0), (.758602, 0, .504284), (-.758602, 0, .504284)))
    if molecule == "tiopronin":
        lines = (Path(__file__).parent/"fixtures/nn_xtb_tiopronin.xyz").read_text().splitlines()
        fields = [line.split() for line in lines[2:2+int(lines[0])]]
        atoms = tuple(f[0] for f in fields)
        xyz = np.asarray([f[1:4] for f in fields], dtype=float)
    elif molecule == "separated-waters":
        atoms = atoms*2
        xyz = np.concatenate((xyz, xyz+np.asarray((50., 0., 0.))))
    calculator = GFN2Calculator(atoms, diagonalizer_backend="numpy")
    checked = []

    def qualify(self, density, *args, **kwargs):
        if molecule == "separated-waters":
            assert self.report.operator_pairs < self.report.full_operator_pairs
        for candidate in (density, density + np.eye(len(density))*1e-3):
            expected_fock, expected_energy = calculator._active_native_context.scf_state_fock(candidate)
            fock, energy = self.fock_energy(self.upload(candidate))
            np.testing.assert_allclose(self.download(fock), expected_fock,
                                       atol=2e-6, rtol=0)
            assert self.scalar(energy) == pytest.approx(expected_energy, abs=1e-5)
            checked.append(True)
        return density

    monkeypatch.setattr(ResidentSCC, "run", qualify)
    monkeypatch.setenv("MATRIX_GFN2_DEVICE", "mps")
    calculator.evaluate(xyz)
    assert len(checked) == 2


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS is unavailable")
def test_mps_failure_is_reported_and_host_result_is_preserved(monkeypatch):
    from matrix_gfn2 import GFN2Calculator
    from matrix_gfn2.resident_mps import ResidentSCC

    def fail(*args, **kwargs):
        raise RuntimeError("injected MPS allocation failure")

    monkeypatch.setattr(ResidentSCC, "run", fail)
    monkeypatch.setenv("MATRIX_GFN2_DEVICE", "mps")
    result = GFN2Calculator(("O", "H", "H"), diagonalizer_backend="numpy").evaluate(
        np.asarray(((0, 0, 0), (.758602, 0, .504284), (-.758602, 0, .504284))))
    execution = result.telemetry.accelerator_execution
    assert not execution["accepted_predictor"]
    assert execution["fallback_reason"] == "injected MPS allocation failure"
    assert result.converged


def test_direct_cpu_solver_does_not_report_requested_mps():
    from matrix_gfn2.density_solver import HybridDensitySolver, SCFSolverPolicy

    builder = HybridDensitySolver(
        overlap=np.eye(2), orthogonalizer=np.eye(2), electrons=2,
        multiplicity=1, temperature_kelvin=300,
        initial_energies=np.asarray((-1, 1)), initial_occupations=np.asarray((2, 0)),
        policy=SCFSolverPolicy(mode="diagonalization"),
        diagonalizer_backend="torch-mps", direct_generalized=True,
    )
    result = builder.solve(np.diag((-1., 1.)))
    assert result.product_backend == "scipy"


def test_auto_stays_on_cpu_without_qualified_crossover(monkeypatch):
    from matrix_gfn2 import GFN2Calculator
    monkeypatch.setenv("MATRIX_GFN2_DEVICE", "auto")
    monkeypatch.delenv("MATRIX_GFN2_MPS_MIN_ORBITALS", raising=False)
    result = GFN2Calculator(("O", "H", "H"), diagonalizer_backend="numpy").evaluate(
        np.asarray(((0, 0, 0), (.758602, 0, .504284), (-.758602, 0, .504284))))
    assert result.telemetry.accelerator_execution["actual"] == "cpu"
    assert result.telemetry.accelerator_execution["selection_reason"] == "no qualified crossover"


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS is unavailable")
def test_device_option_overrides_environment_and_result_cache(monkeypatch):
    from matrix_gfn2 import GFN2Calculator
    monkeypatch.setenv("MATRIX_GFN2_DEVICE", "mps")
    calc = GFN2Calculator(("O", "H", "H"), device="cpu", diagonalizer_backend="numpy")
    xyz = np.asarray(((0, 0, 0), (.758602, 0, .504284), (-.758602, 0, .504284)))
    cpu = calc.evaluate(xyz)
    assert cpu.telemetry.accelerator_execution is None
    calc.device = "mps"
    gpu = calc.evaluate(xyz)
    assert gpu is not cpu
    assert gpu.telemetry.accelerator_execution["actual"] == "torch-mps"
    assert gpu.telemetry.accelerator_execution["accepted_predictor"]


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS is unavailable")
def test_resident_context_updates_geometry_and_is_not_shared_by_clones():
    from matrix_gfn2 import GFN2Calculator
    calc = GFN2Calculator(("O", "H", "H"), device="mps", diagonalizer_backend="numpy",
                         scf_mixer_tolerance=1e-8, scf_energy_tolerance_hartree=1e-10)
    xyz = np.asarray(((0., 0., 0.), (.758602, 0., .504284), (-.758602, 0., .504284)))
    calc.evaluate(xyz)
    context = calc._mps_context
    pointers = [value[1].data_ptr() for value in context._geometry_buffers.values()]
    xyz[1, 2] += .003
    warm = calc.evaluate(xyz)
    assert calc._mps_context is context
    assert pointers == [value[1].data_ptr() for value in context._geometry_buffers.values()]
    report = warm.telemetry.accelerator_execution
    assert report["context_reused"] and report["buffer_reuses"] >= 4
    assert report["host_array_uploads"] == 3
    assert report["device_allocations"] == 0
    fresh = GFN2Calculator(calc.atoms, device="cpu", diagonalizer_backend="numpy",
                          scf_mixer_tolerance=1e-8, scf_energy_tolerance_hartree=1e-10).evaluate(xyz)
    assert abs(warm.energy_hartree-fresh.energy_hartree) < 1e-9
    np.testing.assert_allclose(warm.gradient_hartree_per_bohr, fresh.gradient_hartree_per_bohr,
                               atol=1e-7, rtol=0)
    assert calc._batch_worker_clone()._mps_context is None


def test_sylvester_density_refinement_matches_canonical_solution():
    from matrix_gfn2.density_solver import HybridDensitySolver, SCFSolverPolicy
    from matrix_gfn2.scc import symmetric_orthogonalizer, solve_generalized_symmetric
    rng = np.random.default_rng(12)
    a = rng.normal(size=(10, 10))*.01
    overlap = np.eye(10)+a@a.T
    x = symmetric_orthogonalizer(overlap)
    e = np.concatenate((np.linspace(-2., -.5, 4), np.linspace(.5, 2., 6)))
    inverse_x = np.linalg.inv(x)
    fock = inverse_x@np.diag(e)@inverse_x
    builder = HybridDensitySolver(
        overlap=overlap, orthogonalizer=x, electrons=8, multiplicity=1,
        temperature_kelvin=300, initial_energies=e,
        initial_occupations=np.asarray([2.]*4+[0.]*6),
        policy=SCFSolverPolicy(mode="diagonalization"), diagonalizer_backend="numpy")
    builder.iterative_refinement = True
    builder.solve(fock)
    delta = rng.normal(size=(10, 10))*1e-4
    changed = fock+delta+delta.T
    result = builder.solve(changed)
    _, c = solve_generalized_symmetric(changed, overlap, orthogonalizer=x, diagonalizer_backend="numpy")
    assert result.solver == "occupied-refinement"
    assert builder.canonical_solves == 1
    np.testing.assert_allclose(result.density, 2*c[:, :4]@c[:, :4].T, atol=5e-11, rtol=0)
    # A large change must abandon the nearby-subspace approximation.
    builder.solve(changed+np.diag(np.linspace(-2, 2, 10)))
    assert builder.canonical_solves == 2


def test_cholesky_metric_matches_generalized_eigenprojector():
    from matrix_gfn2.resident_mps import cholesky_orthogonalizer
    from scipy.linalg import eigh
    rng = np.random.default_rng(18)
    a = rng.normal(size=(12, 12))*.1
    s = np.eye(12)+a@a.T
    x = cholesky_orthogonalizer(s)
    np.testing.assert_allclose(x.T@s@x, np.eye(12), atol=1e-14, rtol=0)
    f = rng.normal(size=(12, 12))
    f += f.T
    e, c = eigh(f, s)
    ex, u = np.linalg.eigh(x.T@f@x)
    cx = x@u[:, :4]
    np.testing.assert_allclose(ex, e, atol=1e-13, rtol=0)
    np.testing.assert_allclose(cx@cx.T, c[:, :4]@c[:, :4].T, atol=1e-13, rtol=0)
    with pytest.raises(np.linalg.LinAlgError):
        cholesky_orthogonalizer(np.diag((1., -1.)))


def test_selected_endpoint_operators_are_exact_full_array_slices():
    from matrix_gfn2.multipole import CumulativeMultipoleOperators, _packed_endpoint_operators
    rng = np.random.default_rng(4)
    operators = CumulativeMultipoleOperators(
        np.asarray((0, 0, 1, 1)), rng.normal(size=(4, 3)),
        rng.normal(size=10), rng.normal(size=(10, 3)),
        rng.normal(size=(10, 3, 3)),
    )
    full = _packed_endpoint_operators(operators)
    for indices in (np.asarray((0, 3, 6, 9)), np.asarray((), dtype=int)):
        subset = _packed_endpoint_operators(operators, pair_indices=indices)
        for actual, expected in zip(subset, full, strict=True):
            np.testing.assert_array_equal(actual, expected[indices])


@pytest.mark.parametrize("reuse_blocks", (False, True))
def test_transported_orbitals_refine_in_new_metric_without_initial_diagonalization(reuse_blocks):
    from matrix_gfn2.density_solver import HybridDensitySolver, SCFSolverPolicy
    from scipy.linalg import eigh
    rng = np.random.default_rng(51)
    a = rng.normal(size=(12, 12))*.02
    old_s = np.eye(12)+a@a.T
    fock = np.diag(np.r_[np.linspace(-2, -.5, 5), np.linspace(.5, 2, 7)])
    e, c = eigh(fock, old_s)
    occ = np.r_[np.full(5, 2.), np.zeros(7)]
    s = old_s+np.eye(12)*1e-4
    builder = HybridDensitySolver(
        overlap=s, orthogonalizer=np.eye(12), electrons=10, multiplicity=1,
        temperature_kelvin=300, initial_energies=e, initial_occupations=occ,
        policy=SCFSolverPolicy(mode="diagonalization"), diagonalizer_backend="numpy",
        direct_generalized=True,
    )
    builder.iterative_refinement = True
    builder.reuse_refinement_blocks = reuse_blocks
    assert builder.seed_orbital_reference(c, e, occ)
    _, exact = eigh(fock, s)
    result = builder.solve(fock)
    assert result.solver == "occupied-refinement"
    assert builder.canonical_solves == 0
    np.testing.assert_allclose(result.density, 2*exact[:, :5]@exact[:, :5].T, atol=5e-11, rtol=0)
    metric, gaps = builder._reference_metric, builder._reference_gaps
    result = builder.solve(fock+np.eye(12)*1e-5)
    assert result.solver == "occupied-refinement"
    assert builder._reference_metric is metric and builder._reference_gaps is gaps
    # Invalid metric or electron count rejects transport. Finite-temperature
    # occupation weights do not invalidate a complete orbital frame.
    assert not builder.seed_orbital_reference(c*2, e, occ)
    assert not builder.seed_orbital_reference(c, e, np.ones(12))
    assert builder.seed_orbital_reference(c, e, np.full(12, 10/12))
    builder.temperature_kelvin = 1e5
    assert builder._refine_occupied(fock) is None
    builder.temperature_kelvin = 300
    canonical = builder._diagonalize(fock, used_fallback=False)
    np.testing.assert_allclose(canonical.density, 2*exact[:, :5]@exact[:, :5].T, atol=1e-12, rtol=0)
    assert builder.canonical_solves == 1
    assert builder._reference_metric is None and builder._reference_gaps is None


@pytest.mark.skipif(not _mps_available(), reason="Apple MPS is unavailable")
def test_fp64_seed_selection_rejects_degraded_gpu_density(monkeypatch):
    from matrix_gfn2 import GFN2Calculator
    from matrix_gfn2.resident_mps import ResidentSCC
    xyz = np.asarray(((0., 0., 0.), (.758602, 0., .504284), (-.758602, 0., .504284)))
    calc = GFN2Calculator(("O", "H", "H"), device="mps", diagonalizer_backend="numpy",
                         scf_mixer_tolerance=1e-8, scf_energy_tolerance_hartree=1e-10)
    calc.evaluate(xyz)
    original = ResidentSCC.run

    def degraded(self, *args, **kwargs):
        density = original(self, *args, **kwargs)
        return density+.01*np.eye(len(density))

    monkeypatch.setattr(ResidentSCC, "run", degraded)
    xyz[1, 2] += .001
    result = calc.evaluate(xyz)
    report = result.telemetry.accelerator_execution
    assert report["density_seed_source"] == "cpu-restart"
    assert report["cpu_seed_residual"] < report["gpu_seed_residual"]
    cpu = GFN2Calculator(calc.atoms, device="cpu", diagonalizer_backend="numpy",
                        scf_mixer_tolerance=1e-8, scf_energy_tolerance_hartree=1e-10).evaluate(xyz)
    assert abs(result.energy_hartree-cpu.energy_hartree) < 1e-9
    np.testing.assert_allclose(result.gradient_hartree_per_bohr, cpu.gradient_hartree_per_bohr,
                               atol=1e-7, rtol=0)
