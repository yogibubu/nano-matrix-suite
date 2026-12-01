from __future__ import annotations

import math

import pytest


def test_swart_lindh_screening_reproduces_published_equation_six():
    from matrix_chem import swart_lindh_screening

    assert swart_lindh_screening(1.5, 1.5) == pytest.approx(1.0)
    assert swart_lindh_screening(3.0, 1.5) == pytest.approx(math.exp(-1.0))


def test_swart_lindh_special_edges_use_explicit_effective_order():
    from matrix_chem import swart_lindh_center_screening, swart_lindh_screening

    assert swart_lindh_screening(1.5, 1.5, effective_order=0.25) == pytest.approx(0.25)
    assert swart_lindh_center_screening(effective_order=0.4) == pytest.approx(0.4)


def test_swart_lindh_force_constants_reproduce_published_equation_twelve():
    from matrix_chem import swart_lindh_force_constant

    assert swart_lindh_force_constant("bond", (0.8,)) == pytest.approx(0.35 * 0.8)
    assert swart_lindh_force_constant("angle", (0.8, 0.6)) == pytest.approx(
        0.15 * 0.8 * 0.6
    )
    assert swart_lindh_force_constant("dihedral", (0.8, 0.6, 0.4)) == pytest.approx(
        0.005 * 0.8 * 0.6 * 0.4
    )
    assert swart_lindh_force_constant("improper", (0.8, 0.6, 0.4)) == pytest.approx(
        0.005 * 0.8 * 0.6 * 0.4
    )


def test_swart_lindh_weights_include_published_near_linear_damping():
    from matrix_chem import swart_lindh_primitive_weight

    assert swart_lindh_primitive_weight("angle", (0.8, 0.6), angles_radian=(0.0,)) == (
        pytest.approx(math.sqrt(0.8 * 0.6) * 0.12)
    )
    assert swart_lindh_primitive_weight(
        "dihedral", (0.8, 0.6, 0.4), angles_radian=(math.pi / 2, math.pi / 2)
    ) == pytest.approx((0.8 * 0.6 * 0.4) ** (1.0 / 3.0))


@pytest.mark.parametrize("value", (0.0, -0.1, math.inf, math.nan))
def test_swart_lindh_rejects_undefined_special_edge_orders(value):
    from matrix_chem import swart_lindh_center_screening

    with pytest.raises(ValueError, match="effective_order"):
        swart_lindh_center_screening(effective_order=value)
