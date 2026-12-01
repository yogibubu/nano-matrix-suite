import numpy as np
import pytest

from matrix_trinity.active_bath_partition import (
    complete_active_frame, linear_rechart_packet,
)


def test_active_complement_preserves_full_space_without_duplicate_modes():
    frame = np.linalg.qr(np.random.default_rng(74).normal(size=(12, 7)))[0]
    tangents = frame @ np.array([[1., 0.], [0., .96], [0., .28],
                                 [0., 0.], [0., 0.], [0., 0.], [0., 0.]])
    part = complete_active_frame(frame, tangents)
    np.testing.assert_allclose(part.active.T @ part.bath, 0., atol=1e-14)
    joined = np.column_stack([part.active, part.bath])
    np.testing.assert_allclose(joined.T @ joined, np.eye(7), atol=1e-14)
    np.testing.assert_allclose(joined @ joined.T, frame @ frame.T, atol=1e-14)
    np.testing.assert_allclose(part.active @ part.tangent_coordinates, tangents, atol=1e-14)
    # Dropping the mode with largest overlap would leave this duplication.
    assert abs(part.active[:, 1] @ frame[:, 2]) > .27


@pytest.mark.parametrize('tangents', [np.zeros((4, 1)),
    np.array([[1., 1.], [0., 0.], [0., 0.], [0., 0.]]),
    np.array([[0.], [0.], [0.], [1.]])])
def test_incomplete_or_dependent_active_space_is_rejected(tangents):
    with pytest.raises(ValueError):
        complete_active_frame(np.eye(4)[:, :3], tangents)


def packet():
    rng = np.random.default_rng(381)
    return {key: rng.normal(size=(3,)*rank) for key, rank in
            dict(hessian=2, cubic=3, quartic=4, G=2, G1=3, G2=4).items()}


def test_linear_rechart_preserves_potential_and_kinetic_polynomials():
    old = packet()
    old['gradient'] = np.array([.2, -.3, .4])
    transform = np.array([[1.2, .3, .2], [.1, .9, -.2], [.3, -.1, 1.1]])
    new = linear_rechart_packet(old, transform)
    q = np.array([.1, -.2, .3]); p = np.array([.7, -.4, .2])
    x = transform @ q; px = np.linalg.solve(transform.T, p)

    def potential(field, z):
        return (field['gradient'] @ z + .5*z @ field['hessian'] @ z
                + np.einsum('ijk,i,j,k', field['cubic'], z, z, z)/6
                + np.einsum('ijkl,i,j,k,l', field['quartic'], z, z, z, z)/24)

    def metric(field, z):
        return (field['G'] + np.einsum('ijk,k->ij', field['G1'], z)
                + .5*np.einsum('ijkl,k,l->ij', field['G2'], z, z))

    assert potential(old, x) == pytest.approx(potential(new, q), abs=1e-14)
    assert px @ metric(old, x) @ px == pytest.approx(p @ metric(new, q) @ p, abs=1e-14)
    restored = linear_rechart_packet(new, np.linalg.inv(transform))
    for key in old:
        np.testing.assert_allclose(restored[key], old[key], atol=1e-13)


def test_singular_rechart_is_rejected():
    with pytest.raises(ValueError):
        linear_rechart_packet(packet(), np.zeros((3, 3)))
