"""Regression checks for the recovered geometric router and fragment seed."""

from __future__ import annotations

import numpy as np
import pytest
from types import SimpleNamespace

from matrix_gfn2.fragment_scf_guess import neutral_fragment_scf_guess
from matrix_gfn2.locality import enclosing_pca_ellipsoid
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR


def test_enclosing_shape_separates_compact_cluster_and_chain() -> None:
    cube = np.asarray([
        (x, y, z) for x in (-4.0, 4.0)
        for y in (-4.0, 4.0) for z in (-4.0, 4.0)
    ])
    chain = np.stack((np.arange(40) * 4.0, np.zeros(40), np.zeros(40)), axis=1)
    assert enclosing_pca_ellipsoid(cube).aspect_ratio < 2.0
    assert enclosing_pca_ellipsoid(chain).aspect_ratio > 2.0


def test_automatic_sparse_overflow_falls_back_to_dense_only_when_allowed(monkeypatch) -> None:
    import matrix_gfn2.calculator as calculator_module

    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.74, 0.0, 0.0)))
    expected = GFN2Calculator(("H", "H"), density_solver="diagonalization").evaluate(
        coordinates, compute_bond_orders=False,
    )
    automatic = GFN2Calculator(
        ("H", "H"), density_solver="auto",
        sparse_sp2_min_orbitals=1, sparse_sp2_maximum_fill_fraction=1.0,
    )
    monkeypatch.setattr(
        calculator_module, "enclosing_pca_ellipsoid",
        lambda _coordinates: SimpleNamespace(aspect_ratio=3.0, axes_bohr=(3.0, 1.0, 1.0)),
    )

    def overflow(*_args, **_kwargs):
        raise FloatingPointError("sparse SP2 became non-finite: synthetic overflow")

    monkeypatch.setattr(automatic, "_single_point_sparse", overflow)
    result = automatic.evaluate(coordinates, compute_bond_orders=False)
    assert result.density_solver == "diagonalization"
    assert result.energy_hartree == pytest.approx(expected.energy_hartree, abs=1.0e-10)
    assert automatic._last_sparse_routing["sparse_attempted"]
    assert automatic._last_sparse_routing["fallback"] == "dense_core_diagonalization"

    explicit = GFN2Calculator(
        ("H", "H"), density_solver="sparse-sp2", sparse_sp2_min_orbitals=1,
    )
    monkeypatch.setattr(explicit, "_single_point_sparse", overflow)
    with pytest.raises(FloatingPointError, match="sparse SP2 became non-finite"):
        explicit.evaluate(coordinates, compute_bond_orders=False)


def test_scc_fmm_crossover_preserves_waterlike_energy_and_potential() -> None:
    pytest.importorskip("fmm3dpy")
    from matrix_gfn2.scc import (
        ShellPartition, shell_interaction_matrix, shell_interaction_operator,
    )

    rng = np.random.default_rng(8201)
    waters = 1025  # Four shells per water cross the production 4096-shell gate.
    oxygens = rng.uniform(-40.0, 40.0, size=(waters, 3))
    coordinates = np.empty((3 * waters, 3))
    coordinates[::3] = oxygens
    coordinates[1::3] = oxygens + (1.8, 0.0, 0.0)
    coordinates[2::3] = oxygens + (-0.45, 1.74, 0.0)
    shell_atom = tuple(np.repeat(np.arange(3 * waters), [2, 1, 1] * waters))
    partition = ShellPartition(
        tuple(range(4 * waters)), shell_atom,
        tuple(np.ones(4 * waters)),
        tuple(np.tile((0.4, 0.7, 0.6, 0.6), waters)),
        tuple(np.zeros(4 * waters)),
    )
    charges = np.tile((-0.25, -0.25, 0.25, 0.25), waters)
    direct = shell_interaction_matrix(coordinates, partition) @ charges
    fmm = shell_interaction_operator(coordinates, partition)
    assert type(fmm).__name__ == "FMMShellInteraction"
    approximate = fmm @ charges
    assert abs(0.5 * charges @ (approximate - direct)) < 1.0e-6
    assert np.max(np.abs(approximate - direct)) < 1.0e-6


def test_neutral_fragment_seed_rejects_strong_interfragment_overlap() -> None:
    core = np.diag((-1.0, -0.9))
    atoms = np.asarray((0, 1))
    numbers = np.asarray((2, 2))
    coordinates = np.asarray(((0.0, 0.0, 0.0), (10.0, 0.0, 0.0)))
    radii = np.asarray((1.0, 1.0))

    def fock_and_energy(density: np.ndarray) -> tuple[np.ndarray, float]:
        return core, float(np.sum(density * core))

    overlap = np.asarray(((1.0, 0.18), (0.18, 1.0)))
    with pytest.raises(ValueError, match="interfragment AO overlap"):
        neutral_fragment_scf_guess(
            core, overlap, atoms, numbers, coordinates, radii,
            np.asarray((2.0, 2.0)), 300.0, fock_and_energy,
        )

    density, info = neutral_fragment_scf_guess(
        core, np.eye(2), atoms, numbers, coordinates, radii,
        np.asarray((2.0, 2.0)), 300.0, fock_and_energy,
    )
    assert info["converged"]
    np.testing.assert_allclose(density, 2.0 * np.eye(2))


def test_native_small_scf_uses_the_same_mixer_rms_as_dense_path() -> None:
    coordinates = np.asarray((
        (0.0, 0.0, 0.0), (0.7586, 0.0, 0.5043),
        (-0.7586, 0.0, 0.5043),
    ))
    calculator = GFN2Calculator(
        ("O", "H", "H"), scf_convergence_mode="tblite",
        scf_energy_tolerance_hartree=1.0e-6,
        scf_mixer_tolerance=2.0e-5,
    )
    calculator.evaluate(
        coordinates, compute_bond_orders=False, collect_telemetry=False,
    )
    input_density = calculator._previous_density.copy()
    displaced = coordinates.copy()
    displaced[1, 0] += 1.0e-5
    result = calculator.evaluate(
        displaced, compute_bond_orders=False, collect_telemetry=False,
    )
    trace = calculator._last_scf_trace[-1]
    assert result.iterations == 1
    assert trace["energy_residual_hartree"] < 1.0e-6
    assert trace["mixer_residual_rms"] < 2.0e-5

    _, overlap, *_ = calculator._model(displaced * ANGSTROM_TO_BOHR)
    electrons = int(round(sum(calculator._partition.reference_population)))
    input_density *= electrons / np.sum(input_density * overlap)
    before = calculator._active_native_context.dense_observables(input_density)
    after = calculator._active_native_context.dense_observables(result.density)
    upper = np.triu_indices(3)
    quadrupole_weight = np.where(upper[0] == upper[1], 1., np.sqrt(2.))
    differences = np.concatenate((
        (after[0] - before[0]).ravel(),
        (after[2] - before[2]).ravel(),
        ((after[3][:, upper[0], upper[1]]
          - before[3][:, upper[0], upper[1]]) * quadrupole_weight).ravel(),
    ))
    np.testing.assert_allclose(
        trace["mixer_residual_rms"],
        np.linalg.norm(differences) / np.sqrt(differences.size),
        rtol=1.0e-10, atol=1.0e-12,
    )


def test_native_tblite_restart_keeps_dense_energy_gradient_and_cycle_count(
    monkeypatch,
) -> None:
    import json
    from pathlib import Path

    path = (Path(__file__).resolve().parents[1]
            / "benchmarks/matrix_gfn2_tblite_scaling/"
            "occupied_subspace_glycine8_geometry_20261001.json")
    data = json.loads(path.read_text())
    symbols = tuple(data["symbols"])
    initial = np.asarray(data["coordinates_angstrom"], dtype=float)
    target = initial.copy()
    target[3, 1] += 0.02

    monkeypatch.setenv("MATRIX_GFN2_DISABLE_NATIVE_TBLITE_RESTART", "1")
    previous = GFN2Calculator(symbols, scf_convergence_mode="tblite")
    previous.evaluate(initial, compute_bond_orders=False,
                      collect_telemetry=False)
    baseline = previous.evaluate(target, compute_bond_orders=False,
                                 collect_telemetry=False)

    monkeypatch.delenv("MATRIX_GFN2_DISABLE_NATIVE_TBLITE_RESTART")
    optimized = GFN2Calculator(symbols, scf_convergence_mode="tblite")
    optimized.evaluate(initial, compute_bond_orders=False,
                       collect_telemetry=False)
    current = optimized.evaluate(target, compute_bond_orders=False,
                                 collect_telemetry=False)

    assert current.converged and baseline.converged
    assert current.iterations == optimized._last_scf_trace[-1]["cycle"]
    assert optimized._last_scf_trace[-1]["convergence_residual"] < 2.0e-5
    assert abs(current.energy_hartree - baseline.energy_hartree) < 1.0e-8
    np.testing.assert_allclose(
        current.gradient_hartree_per_bohr,
        baseline.gradient_hartree_per_bohr,
        atol=1.0e-6, rtol=0.0,
    )


@pytest.mark.parametrize("system_index", (4, 7))
def test_connected_medium_molecules_retain_tblite_energy_gradient_agreement(
    system_index: int,
) -> None:
    pytest.importorskip("tblite.interface")
    from benchmarks.matrix_gfn2_tblite_scaling.keymaker_molecular_dense import (
        SYSTEMS, evaluate, geometry,
    )

    numbers, positions, _ = geometry(*SYSTEMS[system_index])
    fast = evaluate("fast-xtb", numbers, positions, 3)
    reference = evaluate("tblite", numbers, positions, 3)
    assert abs(fast["energy_hartree"] - reference["energy_hartree"]) < 3.0e-8
    np.testing.assert_allclose(
        fast["gradient_hartree_per_bohr"],
        reference["gradient_hartree_per_bohr"],
        atol=3.0e-5, rtol=0.0,
    )
