"""Scalar partition tests independent of electronic data or model selection."""
import numpy as np
from matrix_kinetics.capture_pes import HermitePatch, LocalHermiteSurface
from matrix_kinetics.capture_local_orientation import OrientationHermiteResidual


def test_orientation_blend_product_derivatives_symmetry_and_replay():
    q = np.array([[.2, -.5, .2], [.4, .1, -.2], [.5, .4, .3]])
    dx = np.broadcast_to(np.eye(3), (3, 3, 3))
    patches = []
    for sign in (-1., 1.):
        e = .01*sign*q[:, 1] + .02*q[:, 0]**2
        g = np.column_stack((.04*q[:, 0], np.full(3, .01*sign), np.zeros(3)))
        patches.append(HermitePatch.fit(q, e, g, dx, lengths=1., regularization=1e-10))
    surface = LocalHermiteSurface(tuple(patches), np.array([[0., -.4, .2], [0., .4, -.2]]),
                                  np.array([2., 2.]), 'compact_c2')
    model = OrientationHermiteResidual(surface, np.array([.01, 1., 1.]),
                                      ((0, 1, 2), (0, 2, 1)), .2,
                                      projection_stop=3, radial_extent=.4)
    x = np.array([[.003, -.1, .2], [.005, .2, -.1]])
    e, g = model.predict(x)
    for k in range(3):
        h = 1e-8 if k == 0 else 1e-5
        delta = np.eye(3)[k]*h
        fd = (model.energy_values(x+delta)-model.energy_values(x-delta))/(2*h)
        np.testing.assert_allclose(fd, g[:, k], rtol=2e-7, atol=1e-10)
    ep, gp = model.predict(x[:, [0, 2, 1]])
    np.testing.assert_allclose(ep, e, atol=1e-16)
    np.testing.assert_allclose(gp, g[:, [0, 2, 1]], atol=1e-15)
    replay = OrientationHermiteResidual.from_dict(model.to_dict())
    np.testing.assert_array_equal(replay.predict(x)[0], e)
    np.testing.assert_array_equal(replay.predict(x)[1], g)
    angular = x.copy(); angular[:, 0] = 0.
    da = dx[:2].copy(); da[:, :, 0] = 0.
    w, dw = surface.partition(angular, da)
    np.testing.assert_allclose(w.sum(1), 1., atol=1e-15)
    np.testing.assert_allclose(dw.sum(1), 0., atol=1e-15)


def test_orientation_partition_has_no_radial_dependence_and_rejects_missing_coverage():
    import pytest
    surface = LocalHermiteSurface((), np.array([[0., 0.]]), np.array([.5]), 'compact_c2')
    w, dw = surface.partition(np.array([[0., .2]]), np.array([[[0., 0.]]]))
    np.testing.assert_array_equal(w, [[1.]])
    np.testing.assert_array_equal(dw, [[[0.]]])
    with pytest.raises(ValueError, match='outside local fit coverage'):
        surface.partition(np.array([[0., 2.]]), np.zeros((1, 1, 2)))


def test_angular_partition_is_constant_on_a_fixed_orientation_ray():
    from matrix_kinetics.capture_pes import FragmentAngularGramChart
    from matrix_kinetics.capture_local_orientation import gram_orientation_points
    a = np.array([[-.7, 0., 0.], [.7, 0., 0.], [0., .5, 0.]])
    a -= a.mean(0)
    b = np.array([[0., 0., -.4], [0., 0., .4]])
    xyz = np.stack([np.concatenate((a, b+np.array([.3, .4, .5])*r)) for r in (3., 5., 8.)])
    chart = FragmentAngularGramChart(((0, 1, 2), (3, 4)))
    q, jac = chart.jets(xyz)
    c = np.mean(np.sum(a*a, axis=1)) + np.mean(np.sum(b*b, axis=1))
    angular, da = gram_orientation_points(q, jac, np.ones(q.shape[1]), 6, c)
    np.testing.assert_allclose(angular, np.broadcast_to(angular[0], angular.shape), atol=1e-14)
    velocity = np.zeros(15); velocity[9:] = np.tile([.3, .4, .5], 2)
    np.testing.assert_allclose(np.einsum('nkd,k->nd', da, velocity), 0., atol=1e-14)
