"""Regression tests for zero cubic products at exact Fermi degeneracy."""

import numpy as np
import pytest

from matrix_trinity import curvilinear_vpt2 as vpt2


@pytest.mark.parametrize(
    ("coupling", "left", "right", "index", "expected"),
    [
        (vpt2._gdv_overtone_dd_coupling, (2, 0, 0), (0, 2, 0), (0, 0, 1, 1), 3.0),
        (vpt2._gdv_combination_overtone_dd_coupling, (2, 0, 0), (0, 1, 1), (0, 0, 1, 2), 3.0 * np.sqrt(2)),
        (vpt2._gdv_fundamental_dd_coupling, (1, 0, 0), (0, 1, 0), (0, 0, 1, 0), 3.0),
    ],
)
def test_exact_fermi_gap_preserves_finite_quartic_coupling(coupling, left, right, index, expected):
    frequencies = np.array([400.0, 800.0, 400.0])
    cubic = np.zeros((3, 3, 3))
    quartic = np.zeros((3, 3, 3, 3))
    quartic[index] = 24.0
    with np.errstate(divide="raise", invalid="raise"):
        assert coupling(left, right, frequencies, cubic, quartic, cubic, quartic * 0) == pytest.approx(expected)


@pytest.mark.parametrize(("product", "gap"), [(0.0, 0.0), (0.0, 20.0), (4.0, 0.0), (-4.0, 0.0)])
def test_zero_product_or_gap_contributes_zero(product, gap):
    assert vpt2._gdv_regularized_product(product, gap) == 0.0


@pytest.mark.parametrize("product", [-4.0, 4.0])
@pytest.mark.parametrize("gap", [-6.0, 6.0])
def test_nonzero_product_and_gap_retain_signed_expression(product, gap):
    expected = np.sign(product * gap) * (np.sqrt(13.0) - 3.0)
    assert vpt2._gdv_regularized_product(product, gap) == pytest.approx(expected)
