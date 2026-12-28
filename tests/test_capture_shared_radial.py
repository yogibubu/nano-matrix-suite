"""Independent force, symmetry and window checks for shared radial corrections."""
import numpy as np
import pytest
from matrix_kinetics.capture_pes import BOHR_ANGSTROM, FragmentAngularGramChart
from matrix_kinetics.capture_scan_patch import ScanCurve
from matrix_kinetics.capture_shared_radial import SharedRadialInteraction


def fixture():
    x = np.array([[-.7, 0., 0.], [0., .3, 0.], [.7, 0., 0.], [3., .2, .4], [3.3, .7, .5]])
    chart = FragmentAngularGramChart(((0, 1, 2), (3, 4)))
    q = chart.features(x[None])[0, 1:]
    r = np.array([2., 2.4, 3., 3.8, 4.5])
    curve = ScanCurve(r, .02/r**2, -.04/r**3, np.zeros((len(r), 1)))
    p = chart.feature_permutations(((0, 1, 2, 3, 4, 5), (4, 5, 2, 3, 0, 1)))
    refs = [dict(pivot_atoms=[a, 3], center=np.r_[0., q][list(perm)][1:].tolist(),
                 curve=curve.to_dict()) for a, perm in zip((0, 2), p)]
    return x, SharedRadialInteraction(None, chart, np.full(len(q), .4), tuple(refs))


def test_shared_partition_product_rule_and_noncontiguous_input():
    x, field = fixture()
    e, g = field.correction(x[None])
    h = 2e-5
    for k in range(x.size):
        step = np.zeros_like(x); step.flat[k] = h
        finite = (field.correction((x+step)[None])[0]-field.correction((x-step)[None])[0])/(2*h)*BOHR_ANGSTROM
        np.testing.assert_allclose(finite[0], g[0].flat[k], atol=2e-10, rtol=2e-6)
    atom_map = [2, 1, 0, 3, 4]
    moved = np.repeat(x[None], 2, axis=0)[:, atom_map]
    assert not moved.flags.c_contiguous
    se, sg = field.correction(moved)
    np.testing.assert_allclose(se, np.repeat(e, 2), atol=1e-16)
    np.testing.assert_allclose(sg, np.repeat(g[:, atom_map], 2, axis=0), atol=1e-15)


def test_shared_rigid_rotation_and_inversion_covariance():
    x, field = fixture()
    e, g = field.correction(x[None])
    rotation, _ = np.linalg.qr(np.array([[.2, .8, -.4], [.7, .1, .6], [.1, -.8, -.3]]))
    for matrix in (rotation, -rotation):
        se, sg = field.correction((x@matrix+np.array([.3, .5, -.8]))[None])
        np.testing.assert_allclose(se, e, atol=1e-15)
        np.testing.assert_allclose(sg, g@matrix, atol=1e-14)


def test_shared_rejects_nonfinite_centers_and_wrong_fragment_pivots():
    _, field = fixture()
    ref = dict(field.references[0], center=[float('nan')]*len(field.angular_lengths))
    with pytest.raises(ValueError, match='centers'):
        SharedRadialInteraction(None, field.chart, field.angular_lengths, (ref,))
    ref = dict(field.references[0], pivot_atoms=[3, 0])
    with pytest.raises(ValueError, match='fragments'):
        SharedRadialInteraction(None, field.chart, field.angular_lengths, (ref,))


@pytest.mark.parametrize('radius', [1., 1.375, 1.6, 2., 4.5, 4.9, 5.125, 6.])
def test_shared_native_radial_window_boundaries(radius):
    x, field = fixture()
    # One reference isolates the native radial taper at and beyond both edges.
    field = SharedRadialInteraction(None, field.chart, field.angular_lengths, field.references[:1])
    offset = x[4]-x[3]; x[3] = x[0]+[radius, 0., 0.]; x[4] = x[3]+offset
    e, g = field.correction(x[None])
    h = 1e-6
    step = np.zeros_like(x); step[3:, 0] = h
    fd = (field.correction((x+step)[None])[0]-field.correction((x-step)[None])[0])/(2*h)*BOHR_ANGSTROM
    np.testing.assert_allclose(fd, g[:, 3:, 0].sum(1), atol=1e-9)
    if radius <= 1.375 or radius >= 5.125:
        np.testing.assert_array_equal(e, 0.)
        np.testing.assert_array_equal(g, 0.)


@pytest.mark.parametrize('coordinate', ['inverse', 'R'])
@pytest.mark.parametrize('curvature', ['pchip', 'minimum-jerk'])
def test_quintic_continuation_preserves_core_and_boundary_second_jets(coordinate, curvature):
    from matrix_kinetics.capture_shared_radial import QuinticC2RadialWindow
    r = np.array([2., 2.4, 3., 3.8, 4.5])
    curve = ScanCurve(r, .02/r**2, -.04/r**3, np.zeros((len(r), 1)),
                      coordinate=coordinate, curvature=curvature)
    width = np.ptp(r)/4
    window = QuinticC2RadialWindow(curve, width)
    q = np.c_[np.linspace(r[0], r[-1], 29), np.zeros(29)]
    for actual, expected in zip(window.correction(q), curve.jets(q)):
        np.testing.assert_array_equal(actual, expected)
    for radius, poly, jet, outer in ((r[0], window.left, window.ends[0], r[0]-width),
                                    (r[-1], window.right, window.ends[1], r[-1]+width)):
        for derivative in range(3):
            np.testing.assert_allclose(poly.derivative(derivative)(radius), jet[derivative], atol=2e-15)
            np.testing.assert_allclose(poly.derivative(derivative)(outer), 0., atol=2e-15)
        tt = 1/radius if coordinate == 'inverse' else radius
        eps = 2e-6
        numeric_curvature = (curve.jets(np.array([[radius+eps, 0.]]))[1][0, 0]
                             -curve.jets(np.array([[radius-eps, 0.]]))[1][0, 0])/(2*eps)
        np.testing.assert_allclose(jet[2], numeric_curvature, atol=3e-9)
    outside = np.array([[r[0]-width-.1, 0.], [r[-1]+width+.1, 0.]])
    for value in window.correction(outside):
        np.testing.assert_array_equal(value, 0.)


def test_quintic_shared_cartesian_product_rule_in_taper():
    x, old = fixture()
    field = SharedRadialInteraction(None, old.chart, old.angular_lengths, old.references, 'quintic-c2')
    # Put one attachment distance in the left exterior band.
    offset = x[4]-x[3]; x[3] = x[0]+[1.65, .1, .1]; x[4] = x[3]+offset
    _, gradient = field.correction(x[None])
    h = 2e-6
    for k in range(x.size):
        step = np.zeros_like(x); step.flat[k] = h
        finite = (field.correction((x+step)[None])[0]-field.correction((x-step)[None])[0])/(2*h)*BOHR_ANGSTROM
        np.testing.assert_allclose(finite[0], gradient[0].flat[k], atol=2e-10)
