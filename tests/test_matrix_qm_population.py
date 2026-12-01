from __future__ import annotations

import numpy as np
import pytest

from matrix_qm import (
    QMPopulationObservables,
    cm5_charges_from_hirshfeld,
    hirshfeld_charges_from_grid,
    mayer_bond_order_matrix,
    mayer_spin_bond_order_matrix,
)


def test_cm5_mapping_conserves_charge_and_uses_pair_override():
    charges = cm5_charges_from_hirshfeld(
        [1, 8],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        [0.2, -0.2],
    )
    correction = 0.1671 * np.exp(-2.4740 * (1.0 - 0.32 - 0.64))

    assert charges == pytest.approx([0.2 + correction, -0.2 - correction])
    assert float(np.sum(charges)) == pytest.approx(0.0, abs=1.0e-12)


def test_hirshfeld_grid_partition_is_exact_for_disjoint_proatoms():
    charges = hirshfeld_charges_from_grid(
        [1, 1],
        [1.0, 1.0],
        [1.0, 1.0],
        [[1.0, 0.0], [0.0, 1.0]],
        expected_charge=0.0,
    )

    assert charges == pytest.approx([0.0, 0.0])


def test_mayer_restricted_and_spin_resolved_expressions_agree():
    overlap = np.eye(2)
    total = np.asarray([[1.0, 0.5], [0.5, 1.0]])
    restricted = mayer_bond_order_matrix(
        overlap,
        [0, 1],
        density_total=total,
    )
    unrestricted = mayer_bond_order_matrix(
        overlap,
        [0, 1],
        density_alpha=0.5 * total,
        density_beta=0.5 * total,
    )

    assert restricted[0, 1] == pytest.approx(0.25)
    np.testing.assert_allclose(unrestricted, restricted)


def test_mayer_spin_bond_order_is_alpha_minus_beta_and_label_antisymmetric():
    overlap = np.eye(2)
    alpha = np.asarray([[1.0, 0.5], [0.5, 1.0]])
    beta = 0.5 * alpha
    spin = mayer_spin_bond_order_matrix(
        overlap,
        [0, 1],
        density_alpha=alpha,
        density_beta=beta,
    )
    swapped = mayer_spin_bond_order_matrix(
        overlap,
        [0, 1],
        density_alpha=beta,
        density_beta=alpha,
    )
    closed_shell = mayer_spin_bond_order_matrix(
        overlap,
        [0, 1],
        density_alpha=alpha,
        density_beta=alpha,
    )

    assert spin[0, 1] == pytest.approx(0.375)
    np.testing.assert_allclose(swapped, -spin)
    np.testing.assert_allclose(closed_shell, 0.0)


def test_population_contract_rejects_wrong_mayer_dimension():
    with pytest.raises(ValueError, match="natoms x natoms"):
        QMPopulationObservables(
            hirshfeld_charges=np.zeros(2),
            cm5_charges=np.zeros(2),
            mayer_bond_orders=np.zeros((3, 3)),
            electron_count=2.0,
            charge=0.0,
        )
