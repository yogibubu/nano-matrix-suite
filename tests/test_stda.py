from __future__ import annotations

import numpy as np
import pytest

from matrix_gfn2 import (
    GFN2Calculator,
    build_sparse_excitation_basis,
    closed_shell_stda_matrix_derivative,
    grimme_xtb_stda,
    linear_scaling_stda,
)
from matrix_gfn2 import _gfn2_native


def _methane_state(*, derivative_accuracy: bool = False):
    atoms = ("C", "H", "H", "H", "H")
    coordinates = np.asarray(
        (
            (0.000000206674, 0.000000329806, -0.000000028466),
            (-0.588908145328, 0.900492547493, -0.187617602216),
            (-0.480898870507, -0.855821406607, -0.478753116343),
            (0.065748048956, -0.174351552580, 1.076186845134),
            (1.004058760204, 0.129680081888, -0.409816098108),
        )
    )
    state = (
        GFN2Calculator(
            atoms,
            temperature_kelvin=0.0,
            **(
                {"scf_mixer_tolerance": 1.0e-9,
                 "scf_energy_tolerance_hartree": 1.0e-10}
                if derivative_accuracy else {}
            ),
        )
        .evaluate(coordinates, retain_orbitals=True, compute_bond_orders=False)
        .orbital_state
    )
    assert state is not None
    return state


def test_closed_shell_stda_matches_grimme_std2_methane_roots() -> None:
    # The external roots resolve differences below the default SCF stopping ball.
    result = grimme_xtb_stda(
        _methane_state(derivative_accuracy=True), roots=5, spectral_range_ev=20.0
    )
    reference_ev = np.asarray((11.2228, 11.2243, 11.2278, 12.6031, 12.6149))
    np.testing.assert_allclose(
        result.excitation_energies_hartree * 27.211386245988,
        reference_ev,
        rtol=0.0,
        atol=5.0e-5,
    )


def test_closed_shell_stda_rejects_open_shell_reference() -> None:
    state = (
        GFN2Calculator(("O", "H"), charge=0, multiplicity=2)
        .evaluate(
            np.asarray(((0.0, 0.0, 0.0), (0.0, 0.0, 0.97))),
            retain_orbitals=True,
            compute_bond_orders=False,
        )
        .orbital_state
    )
    assert state is not None
    with pytest.raises(ValueError, match="restricted closed shell"):
        grimme_xtb_stda(state)


def test_compiled_davidson_matches_closed_shell_butane_matrix() -> None:
    atoms = ("C",) * 4 + ("H",) * 10
    coordinates = np.asarray(
        [
            (1.912306251733, 0.169486458532, 0.149699070244),
            (0.494657425161, 0.565750997567, -0.230684575641),
            (-0.494657243213, -0.565751371592, 0.040911941299),
            (-1.912306480964, -0.169485955536, -0.339469426989),
            (2.603509648418, 0.993581321044, -0.052852445316),
            (2.243925087939, -0.701132009334, -0.425105106983),
            (1.978792867053, -0.075763400731, 1.214490293630),
            (0.469402280475, 0.835802316903, -1.292859103106),
            (0.205763062703, 1.457650019228, 0.337502710347),
            (-0.469400827578, -0.835803882294, 1.103085771573),
            (-0.205763759852, -1.457649617474, -0.527276294564),
            (-1.978793985183, 0.075767581859, -1.404259438151),
            (-2.603508844823, -0.993581958246, -0.136920491461),
            (-2.243925481868, 0.701129500073, 0.235339153966),
        ]
    )
    state = (
        GFN2Calculator(atoms, temperature_kelvin=0.0)
        .evaluate(coordinates, retain_orbitals=True, compute_bond_orders=False)
        .orbital_state
    )
    assert state is not None
    result = grimme_xtb_stda(state, roots=5, spectral_range_ev=20.0)
    shape = (len(state.atomic_numbers), 3)
    matrix = closed_shell_stda_matrix_derivative(
        state,
        result,
        np.zeros((*shape, state.nao, state.nao)),
        np.zeros((*shape, state.nao, state.nmo)),
        np.zeros((*shape, state.nmo)),
        spectral_range_ev=20.0,
    ).matrix_hartree
    reference = np.linalg.eigvalsh(matrix)[:5]
    assert result.solver_backend == "native-davidson"
    assert result.operator_batches > 0
    np.testing.assert_allclose(
        result.excitation_energies_hartree, reference, rtol=0.0, atol=2.0e-12
    )


def test_native_pair_packed_davidson_matches_dense_eigensolver() -> None:
    rng = np.random.default_rng(8731)
    dense = rng.normal(size=(31, 31))
    dense = 0.03 * (dense + dense.T)
    dense[np.diag_indices_from(dense)] += np.linspace(0.2, 2.0, len(dense))
    rows, columns = np.tril_indices(len(dense), k=-1)
    energies, vectors, converged, _ = _gfn2_native.sparse_symmetric_davidson(
        np.diag(dense), rows, columns, dense[rows, columns], 5, 1.0e-10
    )
    reference = np.linalg.eigvalsh(dense)[:5]
    assert converged
    np.testing.assert_allclose(energies, reference, rtol=0.0, atol=2.0e-10)
    residuals = np.linalg.norm(
        dense @ np.asarray(vectors).T - energies * np.asarray(vectors).T, axis=0
    )
    assert np.max(residuals) < 2.0e-9


def test_local_projectors_and_stda_recover_small_dense_limit() -> None:
    atoms = ("O", "H", "H")
    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.758, 0.0, 0.504), (-0.758, 0.0, 0.504)))
    sparse_calculator = GFN2Calculator(
        atoms, temperature_kelvin=0.0, density_solver="sparse-sp2", sparse_sp2_min_orbitals=1
    )
    ground = sparse_calculator.evaluate(
        coordinates,
        compute_bond_orders=False,
        retain_local_projectors=True,
    )
    assert ground.sparse_projector_state is not None
    basis = build_sparse_excitation_basis(ground.sparse_projector_state, truncation_threshold=0.0)
    occupied = basis.occupied.to_dense()
    virtual = basis.virtual.to_dense()
    np.testing.assert_allclose(occupied.T @ occupied, np.eye(occupied.shape[1]), atol=2.0e-8)
    np.testing.assert_allclose(virtual.T @ virtual, np.eye(virtual.shape[1]), atol=2.0e-8)
    local = linear_scaling_stda(
        ground.sparse_projector_state,
        roots=3,
        excitation_cutoff_bohr=20.0,
        coupling_cutoff_bohr=30.0,
        truncation_threshold=0.0,
    )
    canonical_ground = GFN2Calculator(atoms, temperature_kelvin=0.0).evaluate(
        coordinates, compute_bond_orders=False, retain_orbitals=True
    )
    assert canonical_ground.orbital_state is not None
    canonical = grimme_xtb_stda(canonical_ground.orbital_state, roots=3, spectral_range_ev=80.0)
    assert local.solver_converged
    assert np.max(local.residual_norms_hartree) < 1.0e-8
    np.testing.assert_allclose(
        local.excitation_energies_hartree,
        canonical.excitation_energies_hartree,
        rtol=0.0,
        atol=7.0e-5,
    )
