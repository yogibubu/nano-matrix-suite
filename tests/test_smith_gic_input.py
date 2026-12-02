from pathlib import Path

import numpy as np
import pytest

from matrix_smith.gic_input import (
    coordinate_targets, evaluate_expressions, read_coordinate_input, scan_point_count,
)


def test_expression_derivatives_follow_the_chain_rule(tmp_path: Path):
    path = tmp_path / "ESALC.CONSTRAINTS"
    path.write_text("""coordinates version 1
let r = distance(1,2)
let a = angle(2,1,3)
let t = dihedral(2,1,3,4)
let z = atan2(sin(a),cos(t)) + 0.1 rad * log(r/(1 angstrom))
let u = out_of_plane(1,2,3,4)
let l = linear_bend(1,2,3,4,2)
freeze z
freeze u
freeze l
end
""")
    expressions = tuple(action.expression for action in read_coordinate_input(path, 4))
    xyz = np.array([[0, 0, 0], [1, .1, .2], [-.2, 1, 0], [.4, .15, 1.]])
    values, _, curvature = evaluate_expressions(expressions, xyz, second=True)
    np.testing.assert_allclose(values, [2.08695158255452, .971476976792975, -.810308128010253], atol=1e-12)
    derivatives = []
    for v in np.eye(xyz.size).reshape(-1, 4, 3):
        plus = evaluate_expressions(expressions, xyz + 1e-5*v)[1]
        minus = evaluate_expressions(expressions, xyz - 1e-5*v)[1]
        derivatives.append((plus-minus)/(2e-5))
    np.testing.assert_allclose(curvature, np.asarray(derivatives).transpose(1, 2, 0), atol=3e-7, rtol=0)


def test_grid_order_units_and_periodic_branch(tmp_path: Path):
    path = tmp_path / "ESALC.CONSTRAINTS"
    path.write_text("""coordinates version 1
let r = distance(1,2)
let t = dihedral(1,2,3,4)
scan r from 1 bohr to 2 bohr points 2 relaxed
scan t from 170 deg to 190 deg points 3 relaxed
end
""")
    actions = read_coordinate_input(path, 4)
    assert scan_point_count(actions) == 6
    assert actions[1].expression.periodic
    assert coordinate_targets(actions, 3) == pytest.approx((1, np.deg2rad(190)))
    assert coordinate_targets(actions, 4) == pytest.approx((2, np.deg2rad(170)))
    with pytest.raises(ValueError, match="grid index"):
        coordinate_targets(actions, 7)


def test_expression_units_are_checked(tmp_path: Path):
    path = tmp_path / "ESALC.CONSTRAINTS"
    path.write_text("""coordinates version 1
let q = distance(1,2) + angle(1,2,3)
freeze q
end
""")
    with pytest.raises(ValueError, match="dimensions"):
        read_coordinate_input(path, 3)


def test_named_ring_scan_has_one_grid_axis_and_analytic_derivatives(tmp_path: Path):
    path = tmp_path / "ESALC.CONSTRAINTS"
    path.write_text("""coordinates version 1
ring hex = (1,2,3,4,5,6)
ring_scan hex from chair via boat to envelope1 amplitude 1 bohr points 5
end
""")
    actions = read_coordinate_input(path, 6)
    assert scan_point_count(actions) == 5
    assert coordinate_targets(actions, 1) == pytest.approx((0, 0, 1))
    assert coordinate_targets(actions, 3) == pytest.approx((1, 0, 0))
    assert coordinate_targets(actions, 5) == pytest.approx((np.sqrt(2/3), 0, np.sqrt(1/3)))
    phase = np.pi*np.arange(6)/3
    xyz = np.stack((np.cos(phase), np.sin(phase), .2*np.cos(2*phase)), axis=1)
    expressions = tuple(action.expression for action in actions)
    _, _, curvature = evaluate_expressions(expressions, xyz, second=True)
    derivatives = []
    for v in np.eye(xyz.size).reshape(-1, 6, 3):
        plus = evaluate_expressions(expressions, xyz + 1e-5*v)[1]
        minus = evaluate_expressions(expressions, xyz - 1e-5*v)[1]
        derivatives.append((plus-minus)/(2e-5))
    np.testing.assert_allclose(curvature, np.asarray(derivatives).transpose(1, 2, 0), atol=1e-7, rtol=0)


def test_free_basis_selection_keeps_native_rows():
    from matrix_smith.gic_input import select_free_rows

    base = np.eye(4)
    fixed = np.array([[1., 1., 0, 0], [0, 0, 1., 0]])
    weights = select_free_rows(base, fixed, base)
    assert np.all((weights == 0) | (weights == 1))
    assert np.linalg.matrix_rank(np.vstack((fixed, weights.T @ base))) == len(base)
    with pytest.raises(ValueError, match="Dependent"):
        select_free_rows(base, np.vstack((fixed[0], fixed[0])), base)


@pytest.mark.parametrize(
    ("n", "shapes", "first", "middle", "last"),
    [
        (5, "envelope1_up via twist2 to envelope3_down", (1, 0), None, None),
        (6, "chair2 via boat2_down to chair3", (0, 0, -1), (.5, -np.sqrt(3)/2, 0), (0, 0, 1)),
    ],
)
def test_position_and_face_in_ring_targets(tmp_path, n, shapes, first, middle, last):
    path = tmp_path / "ESALC.CONSTRAINTS"
    atoms = ",".join(str(i) for i in range(1, n + 1))
    path.write_text(f"""coordinates version 1
ring loop = ({atoms})
ring_scan loop from {shapes} amplitude 1 bohr points 3
end
""")
    actions = read_coordinate_input(path, n)
    assert coordinate_targets(actions, 1) == pytest.approx(first)
    if n == 5:
        phase = 4*np.pi*np.arange(n)/n
        fourier = np.stack((np.cos(phase), np.sin(phase)))
        delta = fourier[:, 1] - fourier[:, 2]
        middle, last = delta/np.linalg.norm(delta), -fourier[:, 2]
        angle = 2*np.pi*np.arange(n)/n
        xyz = np.stack((np.cos(angle), np.sin(angle), .2*np.cos(2*angle)), axis=1)
        expr = tuple(action.expression for action in actions)
        _, _, hessian = evaluate_expressions(expr, xyz, second=True)
        for column, probe in enumerate(np.eye(3*n).reshape(-1, n, 3)):
            plus = evaluate_expressions(expr, xyz + 1e-5*probe)[1]
            minus = evaluate_expressions(expr, xyz - 1e-5*probe)[1]
            np.testing.assert_allclose(hessian[:, :, column], (plus-minus)/(2e-5), atol=1e-7, rtol=0)
    assert coordinate_targets(actions, 2) == pytest.approx(middle)
    assert coordinate_targets(actions, 3) == pytest.approx(last)


def test_ring_scan_keeps_nonplanar_segments_at_constant_amplitude(tmp_path):
    path = tmp_path / "ESALC.CONSTRAINTS"
    path.write_text("""coordinates version 1
ring hex = (1,2,3,4,5,6)
ring_scan hex from chair via boat to chair_down amplitude 1 bohr points 9
end
""")
    actions = read_coordinate_input(path, 6)
    points = np.asarray([coordinate_targets(actions, i) for i in range(1, 10)])
    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1.0, atol=1e-14)
    np.testing.assert_allclose(points[2], np.sqrt(.5)*np.array([1., 0., 1.]), atol=1e-14)


def test_opposite_puckers_require_explicit_intermediate(tmp_path):
    path = tmp_path / "ESALC.CONSTRAINTS"
    text = """coordinates version 1
ring loop = (1,2,3,4)
ring_scan loop from pucker_up to pucker_down amplitude 1 bohr points 5
end
"""
    path.write_text(text)
    with pytest.raises(ValueError, match="explicit intermediate"):
        read_coordinate_input(path, 4)
    path.write_text(text.replace("up to", "up via planar to"))
    actions = read_coordinate_input(path, 4)
    assert coordinate_targets(actions, 3) == (0.,)


@pytest.mark.parametrize("ring_size", [4, 5, 6])
def test_leaving_planar_ring_carries_substituents_in_anchor_frame(tmp_path, ring_size):
    from matrix_link.gic_scan import _leave_planar_seed

    source = tmp_path / "ESALC.CONSTRAINTS"
    atoms = ",".join(str(i) for i in range(1, ring_size+1))
    target = "pucker_up" if ring_size == 4 else "envelope1"
    source.write_text(f"""coordinates version 1
ring loop = ({atoms})
ring_scan loop from planar to {target} amplitude 0.2 angstrom points 2
end
""")
    actions = read_coordinate_input(source, ring_size+1)
    angle = 2*np.pi*np.arange(ring_size)/ring_size
    reference = np.vstack((np.stack((np.cos(angle), np.sin(angle), np.zeros(ring_size)), axis=1),
                           [1.4, .1, .9]))
    projected = reference.copy()
    projected[:ring_size, 2] = .1*np.cos(2*angle)
    bonds = [(i, (i+1)%ring_size) for i in range(ring_size)] + [(0, ring_size)]
    shifted = _leave_planar_seed(actions, range(len(actions)), bonds, reference, projected)

    np.testing.assert_array_equal(shifted[:ring_size], projected[:ring_size])
    old_side, new_side = reference[-1]-reference[0], shifted[-1]-shifted[0]
    assert np.linalg.norm(old_side) == pytest.approx(np.linalg.norm(new_side))

    def anchor_axes(xyz):
        forward, backward = xyz[1]-xyz[0], xyz[ring_size-1]-xyz[0]
        normal = np.cross(forward, backward)
        return forward/np.linalg.norm(forward), normal/np.linalg.norm(normal)

    for old_axis, new_axis in zip(anchor_axes(reference), anchor_axes(shifted), strict=True):
        assert old_side @ old_axis == pytest.approx(new_side @ new_axis)


def test_zero_component_does_not_make_an_already_puckered_ring_planar(tmp_path):
    from matrix_link.gic_scan import _leave_planar_seed

    source = tmp_path / "ESALC.CONSTRAINTS"
    source.write_text("""coordinates version 1
ring loop = (1,2,3,4,5)
scan loop_q2c from 0.0 angstrom to 0.2 angstrom points 2 relaxed
end
""")
    actions = read_coordinate_input(source, 6)
    angle = 2*np.pi*np.arange(5)/5
    reference = np.vstack((np.stack((np.cos(angle), np.sin(angle), .1*np.sin(2*angle)), axis=1),
                           [1.4, .1, .9]))
    projected = reference.copy()
    projected[:5, 2] += .1*np.cos(2*angle)
    bonds = [(i, (i+1)%5) for i in range(5)] + [(0, 5)]
    after = _leave_planar_seed(actions, (0,), bonds, reference, projected)
    np.testing.assert_array_equal(after, projected)
