import numpy as np
import pytest

from matrix_architect.stationary_reference import stationary_qm_point
from matrix_chem.geometry_alignment import rotation_matrix_from_vector


def test_stationary_data_are_independent_of_backend_orientation():
    rng = np.random.default_rng(73)
    ref = rng.normal(size=(4, 3))
    x = ref + rng.normal(size=ref.shape) * 0.02
    gref = rng.normal(size=12) * 1.e-4
    h = rng.normal(size=(12, 12))
    h = h @ h.T
    delta = (x - ref).ravel()
    g = gref + h @ delta
    energy = -12 + gref @ delta + 0.5 * delta @ h @ delta
    rot = rotation_matrix_from_vector(np.array([0.7, -0.4, 1.1]))
    transform = np.kron(np.eye(4), rot)
    point = stationary_qm_point(
        coordinates=x @ rot + [2., 3., -1.], energy=energy,
        gradient=(g.reshape(4, 3) @ rot).ravel(), hessian=transform.T @ h @ transform,
        target_coordinates=x, reference_coordinates=ref,
        reference_energy=-12., reference_gradient=gref,
    )
    np.testing.assert_allclose(point.coordinates, x, atol=2.e-15)
    np.testing.assert_allclose(point.energy, 0.5 * delta @ h @ delta, atol=2.e-15)
    np.testing.assert_allclose(point.gradient, h @ delta, atol=2.e-14)
    np.testing.assert_allclose(point.hessian, h, atol=4.e-14)


def test_linear_energy_subtraction_matches_gradient_and_leaves_hessian():
    ref = np.array([[0., 0., 0.], [1., 0., 0.], [.3, 1., 0.]])
    x = ref + 0.015
    h = np.diag(np.arange(1, 10))
    gref = np.arange(9) * 0.0001
    def evaluate(x):
        dx = (x-ref).ravel()
        return stationary_qm_point(
            coordinates=x, energy=12 + gref @ dx + 0.5 * dx @ h @ dx,
            gradient=gref+h@dx, hessian=h, target_coordinates=x,
            reference_coordinates=ref, reference_energy=12., reference_gradient=gref,
            minimum_energy=11.,
        )
    p = evaluate(x)
    fd = np.zeros(9)
    for k in range(9):
        xp, xm = x.copy(), x.copy()
        xp.flat[k] += 1.e-5
        xm.flat[k] -= 1.e-5
        fd[k] = (evaluate(xp).energy-evaluate(xm).energy)/2.e-5
    np.testing.assert_allclose(fd, p.gradient, atol=2.e-10)
    np.testing.assert_allclose(p.hessian, h, atol=1.e-14)
    np.testing.assert_allclose(evaluate(ref).gradient, 0., atol=1.e-17)
    assert evaluate(ref).energy == pytest.approx(11.)


def test_rejects_derivatives_from_another_geometry():
    x = np.array([[0., 0., 0.], [1., 0., 0.], [.3, 1., 0.]])
    other = x.copy()
    other[1, 0] += 0.01
    with pytest.raises(ValueError, match="different points"):
        stationary_qm_point(
            coordinates=x, energy=0., gradient=np.zeros(9), hessian=None,
            target_coordinates=other, reference_coordinates=x,
            reference_energy=0., reference_gradient=np.zeros(9),
        )
