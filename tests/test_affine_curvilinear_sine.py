import numpy as np
import pytest

from matrix_dvr.curvilinear_sine import CurvilinearSineDVR


def test_affine_scaling_preserves_full_variable_metric_spectrum():
    origin = np.array([1.3])
    transform = np.array([[.4]])
    metric = lambda s: (1.2+.1*s[:, 0]**2)[:, None, None]
    volume = lambda s: (.3*s[:, 0])[:, None]
    potential = lambda s: 12*(s[:, 0]-1.1)**2
    original = CurvilinearSineDVR([[.5, 2.1]], [9], [24], metric, volume, potential)
    common = CurvilinearSineDVR.from_affine_chart([[-2, 2]], [9], [24],
        origin=origin, transform=transform, kinetic_cm=metric,
        log_volume_gradient=volume, potential_cm=potential)
    eye = np.eye(9)
    # Both discretizations represent exactly the same physical domain/basis.
    assert np.column_stack([original@v for v in eye]) == pytest.approx(
        np.column_stack([common@v for v in eye]), abs=1e-11)
    assert common.original_points == pytest.approx(original.points, abs=1e-14)


def test_affine_shear_transports_mixed_metric_and_volume_connection():
    a = np.array([[.8, .2], [-.1, 1.2]])
    origin = np.array([1., 2.])
    g = np.array([[2., .3], [.3, 1.]])
    c = np.array([.3, -.2])
    op = CurvilinearSineDVR.from_affine_chart([[-1, 1], [-1, 1]], [3, 4], [7, 8],
        origin=origin, transform=a, kinetic_cm=lambda s: np.broadcast_to(g, (len(s), 2, 2)),
        log_volume_gradient=lambda s: np.broadcast_to(c, s.shape),
        potential_cm=lambda s: (s*s).sum(axis=1))
    inverse = np.linalg.inv(a)
    assert op.metric.reshape(-1, 2, 2) == pytest.approx(np.broadcast_to(inverse@g@inverse.T, (56, 2, 2)))
    assert op.connection.reshape(-1, 2) == pytest.approx(np.broadcast_to(c@a/2, (56, 2)))
    assert op.potential.ravel() == pytest.approx((op.original_points**2).sum(axis=1))
    with pytest.raises(ValueError, match='invertible'):
        CurvilinearSineDVR.from_affine_chart([[-1, 1]]*2, [3, 4], [7, 8],
            origin=origin, transform=np.ones((2, 2)), kinetic_cm=lambda s: g,
            log_volume_gradient=lambda s: c, potential_cm=lambda s: 0.)
