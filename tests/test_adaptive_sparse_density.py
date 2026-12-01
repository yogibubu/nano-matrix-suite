"""Sparse-product audit and independent dense parity of local domains."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.adaptive_sparse_density import (
    _grow_from_external_residual, adaptive_sparse_density_scf,
)
from matrix_gfn2.locality import localized_domains_from_atom_neighbors
from matrix_gfn2.localized_solver import SparseSymmetricMatrix


def test_residual_growth_adds_only_the_largest_missing_atom_pair():
    domains = localized_domains_from_atom_neighbors(
        ((0,), (1,), (2,)), (0, 1, 2),
    )
    residual = np.asarray(((0.0, -0.002, 0.0),
                           (0.002, 0.0, 0.005),
                           (0.0, -0.005, 0.0)))
    grown, added = _grow_from_external_residual(
        domains, csr_matrix(residual), tolerance=1.0e-6,
        maximum_atom_pairs=1,
    )
    assert added == 1
    assert grown.dense_mask()[1, 2]
    assert not grown.dense_mask()[0, 1]


def test_adaptive_sparse_density_expands_a_failed_water_domain(monkeypatch):
    monkeypatch.setenv("MATRIX_EXPERIMENTAL_AO_PAIR_CUTOFF_BOHR", "20")
    monomer = np.asarray(((0.0, 0.0, 0.0), (0.96, 0.0, 0.0),
                          (-0.24, 0.93, 0.0)))
    positions = np.vstack([
        monomer + 3.2 * np.asarray((x, y, z))
        for x in range(2) for y in range(2) for z in range(2)
    ])
    symbols = ("O", "H", "H") * 8
    reference = GFN2Calculator(symbols).evaluate(
        positions, compute_bond_orders=False, collect_telemetry=False,
    )
    def forbid_dense(self):
        raise AssertionError("adaptive sparse audit materialized an AO square")

    monkeypatch.setattr(SparseSymmetricMatrix, "to_dense", forbid_dense)
    certified = adaptive_sparse_density_scf(
        symbols, positions,
        domain_schedule=((4.0, 0), (20.0, 1)),
        reference_result=reference,
    )
    assert len(certified.attempts) >= 2
    assert certified.attempts[0].failure is not None
    assert certified.attempts[-1].failure is None
    assert certified.attempts[-1].maximum_orthogonal_residual <= 1.0e-6
    assert certified.attempts[-1].maximum_idempotency_error <= 1.0e-6
    assert certified.attempts[-1].reference_energy_error_hartree < 1.0e-7
    assert (
        certified.attempts[-1].reference_gradient_error_hartree_per_bohr
        < 1.0e-6
    )
    assert abs(certified.result.energy_hartree - reference.energy_hartree) < 1.0e-7
    assert np.max(abs(
        certified.result.gradient_hartree_per_bohr
        - reference.gradient_hartree_per_bohr
    )) < 1.0e-6
    with pytest.raises(RuntimeError, match="without a sparse projector certificate"):
        adaptive_sparse_density_scf(
            symbols, positions,
            domain_schedule=((20.0, 1),),
            maximum_residual_expansions=0,
            reference_result=replace(
                reference, energy_hartree=reference.energy_hartree + 1.0e-4,
            ),
        )
