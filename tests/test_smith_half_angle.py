import numpy as np
import pytest

from matrix_smith.trigonometric import HalfAngleCoordinate, half_angle_ring_gic_lines


@pytest.mark.parametrize("n", [1, 2, 3])
def test_identity_inverse_and_cartesian_chain_rule(n):
    transform = HalfAngleCoordinate(0.13, harmonic=n)
    x = 0.21
    theta = lambda z: 0.3 + z + 0.2 * z * z
    value = lambda z: float(transform.evaluate(theta(z))[0])
    s, b, bp = transform.transform_derivatives(theta(x), [1 + 0.4*x], [[0.4]])
    h = 1e-4
    assert (1-np.cos(n*(theta(x)-0.13))) == pytest.approx(n*n*s*s/2, abs=1e-14)
    assert transform.inverse(s) == pytest.approx(theta(x))
    assert b[0] == pytest.approx((value(x+h)-value(x-h))/(2*h), abs=1e-7)
    assert bp[0, 0] == pytest.approx((value(x+h)-2*value(x)+value(x-h))/h**2, abs=1e-7)


def test_branch_guard_does_not_wrap_or_accept_another_period():
    transform = HalfAngleCoordinate(0)
    for angle in (np.pi, 4*np.pi, float("nan"), 3.0):
        with pytest.raises(ValueError):
            transform.evaluate(angle)
    with pytest.raises(ValueError):
        transform.inverse(2)


@pytest.mark.parametrize("kwargs", [
    {"harmonic": 0}, {"harmonic": 1.5}, {"harmonic": True},
    {"reference_radian": float("nan")}, {"minimum_slope": 0},
])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        HalfAngleCoordinate(**({"reference_radian": 0} | kwargs))


def test_export_preserves_count_labels_and_flags():
    coords = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 1, .4]])
    source = ["GIC001 = R(1,2)", "RPck0001(Frozen) = D(1,2,3,4)"]
    lines, specs = half_angle_ring_gic_lines(source, coords)
    assert len(lines) == len(source)
    assert lines[0] == source[0]
    assert lines[1].startswith("RPck0001(Frozen) = (2)*SIN((0.5)*(ATAN2(")
    assert "D(1,2,3,4)" in lines[1]
    assert specs["RPck0001"].evaluate(specs["RPck0001"].reference_radian)[0] == 0


def test_export_fails_closed_for_unsupported_or_missing_ring_rows():
    coords = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 1, .4]])
    for lines in (["RPck0001 = H(1,2,3,4)"], ["RPck0001 = 2*D(1,2,3,4)"],
                  ["GIC001 = R(1,2)"], ["RPck0001 = D(1,2,3,5)"]):
        with pytest.raises(ValueError):
            half_angle_ring_gic_lines(lines, coords)


def test_support_and_rank_preserved():
    transform = HalfAngleCoordinate(0)
    row = np.array([1., 0., 0., -1., 0., 0.])
    _, mapped, second = transform.transform_derivatives(.4, row, np.zeros((6, 6)))
    assert np.array_equal(np.flatnonzero(row), np.flatnonzero(mapped))
    assert np.all(second[1:3, :] == 0)
    assert np.linalg.matrix_rank(np.diag([1., 1., mapped[0]])) == 3
