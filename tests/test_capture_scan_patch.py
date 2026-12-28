"""Conservative derivatives and compact supports for acquired radial scans."""
import numpy as np
import pytest
from matrix_kinetics.capture_scan_patch import ScanChart, ScanCurve, ScanPatch
from matrix_kinetics.capture_pes import BOHR_ANGSTROM


@pytest.mark.parametrize('coordinate', ['inverse', 'R'])
@pytest.mark.parametrize('curvature', ['pchip', 'minimum-jerk'])
def test_scan_curve_preserves_jets_and_has_one_scalar_derivative(coordinate, curvature):
    r = np.array([2., 2.2, 2.5, 2.9])
    energy = .01/r**2; radial = -.02/r**3
    angular = np.column_stack((.003/r, -.002*r))
    curve = ScanCurve(r, energy, radial, angular, coordinate=coordinate, curvature=curvature)
    q = np.c_[r, np.zeros((len(r), 2))]
    e, g = curve.jets(q)
    np.testing.assert_allclose(e, energy, atol=1e-16)
    np.testing.assert_allclose(g[:, 0], radial, atol=1e-15)
    np.testing.assert_allclose(g[:, 1:], angular, atol=1e-16)
    query = np.array([[2.13, .02, -.04], [2.65, -.01, .02]])
    e, g = curve.jets(query)
    for i in range(3):
        step = np.eye(3)[i]*1e-5
        finite = (curve.jets(query+step)[0]-curve.jets(query-step)[0])/(2e-5)
        np.testing.assert_allclose(finite, g[:, i], atol=1e-11, rtol=2e-8)
    replay = ScanCurve.from_dict(curve.to_dict())
    np.testing.assert_allclose(replay.jets(query)[0], e, atol=1e-16)


@pytest.mark.parametrize('partner', [(3,), (3, 4)])
def test_scan_chart_cartesian_chain_rule(partner):
    x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [2., .1, .2], [2.1, .1, 1.2]])
    direction = np.array([0., 0., 1.])
    chart = ScanChart((0, 1, 2), partner, np.zeros(3), np.eye(3), direction, np.eye(3)[:, :2])
    q, jac = chart.jets(x[None])
    for i in range(x.size):
        step = np.zeros_like(x); step.flat[i] = 1e-5*BOHR_ANGSTROM
        finite = (chart.features((x+step)[None])-chart.features((x-step)[None]))/(2e-5)
        np.testing.assert_allclose(finite[0], jac[0, i], atol=2e-11, rtol=2e-7)
    replay = ScanChart.from_dict(chart.to_dict())
    np.testing.assert_allclose(replay.features(x[None]), q, atol=1e-16)


def test_compact_patch_support_derivatives_and_zero_exterior():
    r = np.array([2., 2.3, 2.6])
    curve = ScanCurve(r, .01/r**2, -.02/r**3, np.column_stack((.003/r, -.002*r)))
    zero = ScanCurve(r, np.zeros(3), np.zeros(3), np.zeros((3, 2)))
    chart = ScanChart((0, 1, 2), (3,), np.zeros(3), np.eye(3), np.array([]), np.empty((3, 0)))
    patch = ScanPatch(chart, curve, zero, .3, .15, (0, 1, 2))
    query = np.array([[1.91, .05, -.03], [2.2, -.06, .01], [2.68, .01, .05]])
    e, g = patch.correction(query)
    for i in range(3):
        step = np.eye(3)[i]*1e-6
        finite = (patch.correction(query+step)[0]-patch.correction(query-step)[0])/(2e-6)
        np.testing.assert_allclose(finite, g[:, i], atol=2e-11, rtol=2e-7)
    outside = np.array([[1., 0., 0.], [5., 0., 0.], [2.3, .4, 0.]])
    ee, gg = patch.correction(outside)
    np.testing.assert_array_equal(ee, 0.); np.testing.assert_array_equal(gg, 0.)
    replay = ScanPatch.from_dict(patch.to_dict())
    np.testing.assert_allclose(replay.correction(query)[0], e, atol=1e-16)


def test_exterior_quintic_preserves_scan_core_and_joins_residual_jets():
    radii = np.array([2., 2.3, 2.6])
    electronic = ScanCurve(radii, .01/radii**2, -.02/radii**3,
                           np.column_stack((.003/radii, -.002*radii)))
    parent = ScanCurve(radii, .005*radii, np.full(3, .005), np.full((3, 2), .001),
                       coordinate='R')
    chart = ScanChart((0, 1, 2), (3,), np.zeros(3), np.eye(3), np.array([]), np.empty((3, 0)))
    legacy = ScanPatch(chart, electronic, parent, .3, .4, (0, 1, 2))
    patch = ScanPatch(chart, electronic, parent, .3, .4, (0, 1, 2), radial_continuation='quintic-c2')
    core = np.c_[radii, np.full(3, .04), np.full(3, -.02)]
    for new, old in zip(patch.correction(core), legacy.correction(core), strict=True):
        np.testing.assert_array_equal(new, old)
    query = np.array([[1.8, .03, -.01], [2.8, -.02, .05]])
    _, gradients = patch.correction(query)
    step = 1e-6
    for axis, increment in enumerate(np.eye(3)*step):
        finite = (patch.correction(query+increment)[0]-patch.correction(query-increment)[0])/(2*step)
        np.testing.assert_allclose(finite, gradients[:, axis], atol=2e-11, rtol=2e-7)
    for endpoint in (1.6, 2., 2.6, 3.):
        q = np.array([[endpoint, .04, -.02]])
        _, center = patch.correction(q)
        _, left = patch.correction(q-[[step, 0., 0.]])
        _, right = patch.correction(q+[[step, 0., 0.]])
        np.testing.assert_allclose((center-left)/step, (right-center)/step, atol=2e-5, rtol=1e-4)
    for field in patch.correction(np.array([[1.5, 0., 0.], [3.1, 0., 0.]])):
        np.testing.assert_array_equal(field, 0.)
    restored = ScanPatch.from_dict(patch.to_dict())
    assert restored.radial_continuation == 'quintic-c2'
    np.testing.assert_array_equal(restored.correction(query)[0], patch.correction(query)[0])


def test_overlap_repulsion_vanishes_on_training_domain_and_is_conservative():
    from matrix_kinetics.capture_scan_patch import OverlapRepulsion

    wall = OverlapRepulsion(1.3, .015, .02)
    pairs = ((0, 1), (0, 2))
    xyz = np.array([[[0., 0., 0.], [1.27, .01, 0.], [0., 1.31, 0.]],
                    [[0., 0., 0.], [1.3, 0., 0.], [0., 1.31, 0.]]])
    energy, grad = wall.jets(xyz, pairs)
    np.testing.assert_array_equal(energy, wall.values(xyz, pairs))
    assert energy[0] > 0.
    assert energy[1] == 0.
    np.testing.assert_array_equal(grad[1], 0.)
    np.testing.assert_array_equal(grad.sum(axis=1), 0.)
    for atom in range(3):
        for axis in range(3):
            moved = np.zeros_like(xyz)
            moved[:, atom, axis] = 1e-6*BOHR_ANGSTROM
            finite = (wall.values(xyz+moved, pairs)-wall.values(xyz-moved, pairs))/(2e-6)
            np.testing.assert_allclose(finite, grad[:, atom, axis], atol=1e-9, rtol=2e-8)
    np.testing.assert_allclose(wall.values(xyz+1., pairs), energy, atol=1e-14, rtol=0.)


def test_angular_quintic_has_no_interval_overshoot_and_is_c2():
    radii = np.array([2., 2.2, 2.3, 2.6, 3.])
    coefficients = np.array([[0., 1.], [.01, .8], [.011, .2], [.4, .1], [.8, .15]])
    curve = ScanCurve(radii, np.zeros(5), np.zeros(5), coefficients)
    for i in range(4):
        r = np.linspace(radii[i], radii[i+1], 101)
        q = np.c_[r, np.zeros((len(r), 2))]
        _, g = curve.jets(q)
        low = np.minimum(coefficients[i], coefficients[i+1])
        high = np.maximum(coefficients[i], coefficients[i+1])
        assert np.all(g[:, 1:] >= low-1e-14)
        assert np.all(g[:, 1:] <= high+1e-14)
    knots = (1/radii)[::-1]
    np.testing.assert_allclose(curve.angular.derivative(2)(knots), 0., atol=1e-10)


def test_parent_restriction_grid_preserves_acquired_high_curvature_jets():
    from matrix_kinetics.capture_scan_patch import acquired_knot_radial_grid
    lo, hi = 2., 6.
    acquired = np.array([2., 2.37, 3.11, 4.42, 6.])
    grid = acquired_knot_radial_grid(lo, hi, 1., acquired)
    base = np.linspace(1., 7., 257)
    assert np.all(np.isin(base, grid))
    assert np.all(np.isin(acquired, grid))
    # Narrow conservative structure that the old off-node grid undersamples.
    def jets(r):
        d = r-2.37; denominator = 1+(d/.017)**2
        return .003/denominator, -.006*d/.017**2/denominator**2, np.zeros((len(r), 1))
    e, g, a = jets(grid)
    curve = ScanCurve(grid, e, g, a)
    qe = np.c_[acquired, np.zeros(len(acquired))]
    actual_e, actual_g = curve.jets(qe)
    expected_e, expected_g, _ = jets(acquired)
    np.testing.assert_allclose(actual_e, expected_e, atol=1e-16)
    np.testing.assert_allclose(actual_g[:,0], expected_g, atol=1e-13)


def test_parent_restriction_grid_avoids_roundoff_duplicate_intervals():
    from matrix_kinetics.capture_scan_patch import acquired_knot_radial_grid
    base = np.linspace(1.,7.,257)
    required = np.array([2., np.nextafter(base[80], np.inf), 6.])
    grid = acquired_knot_radial_grid(2.,6.,1.,required)
    assert np.all(np.isin(required,grid))
    assert np.min(np.diff(grid))>1e-10
    with pytest.raises(ValueError,match='interval'):
        acquired_knot_radial_grid(2.,6.,1.,[7.])


def test_scan_coverage_extends_both_axes_without_changing_curves():
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction, extend_scan_patch_supports
    radii = np.array([2., 2.3, 2.6])
    curve = ScanCurve(radii, .01*radii, np.full(3, .01), np.zeros((3, 2)), coordinate='R')
    zero = ScanCurve(radii, np.zeros(3), np.zeros(3), np.zeros((3, 2)))
    chart = ScanChart((0, 1, 2), (3,), np.zeros(3), np.eye(3), np.array([]), np.empty((3, 0)))
    patch = ScanPatch(chart, curve, zero, .1, .2, (0, 1, 2))
    parent = object(); field = ScanCompletedPairInteraction(parent, (patch,))
    xyz = np.repeat(np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [2.2, 0., 0.]]]), 3, axis=0)
    xyz[1, 3] = [2.2, 1., .4]  # Angular exterior.
    xyz[2, 3] = [5., 0., 0.]  # Radial exterior.
    extended, report = extend_scan_patch_supports(field, xyz)
    assert report['previous_active_patch_count'] == [1, 0, 0]
    assert report['extended_active_patch_count'] == [1, 1, 1]
    assert max(report['extended_nearest_joint_ratio']) <= .5
    assert extended.parent is parent
    assert extended.patches[0].electronic is curve
    assert extended.patches[0].parent is zero
    assert field.patches[0].support == .1
    assert field.patches[0].transition_width == .2
    query = np.array([[2.2, .03, -.01], [2.7, .05, .02]])
    actual, grad = extended.patches[0].correction(query)
    assert np.isfinite(actual).all() and np.isfinite(grad).all()
    for i in range(3):
        delta = np.eye(3)[i]*1e-6
        finite = (extended.patches[0].correction(query+delta)[0]
                  - extended.patches[0].correction(query-delta)[0])/(2e-6)
        np.testing.assert_allclose(finite, grad[:, i], atol=2e-11, rtol=2e-7)
    same, repeated = extend_scan_patch_supports(extended, xyz)
    assert repeated['width_factor'] == pytest.approx(1., abs=1e-14)
    assert same.patches[0].support == pytest.approx(extended.patches[0].support, abs=1e-14)
