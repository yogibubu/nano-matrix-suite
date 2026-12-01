import numpy as np
import pytest

from matrix_gaussian.archive import archive_cartesian_dipole_derivatives
from matrix_trinity.property_basis_transfer import (
    linear_matched_basis_transfer, transport_cartesian_dipole_derivatives,
)
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives


def archive(values=None):
    property_entry = "" if values is None else "\\DipoleDeriv=" + values
    return r"1\1\GINC-test\\Version=test" + property_entry + r"\\@"


def test_archive_layout_and_last_complete_job():
    values = np.arange(18.)
    text = archive(",".join(map(str, values)))
    expected = values.reshape(6, 3).T
    np.testing.assert_array_equal(archive_cartesian_dipole_derivatives(text, size=6), expected)
    np.testing.assert_array_equal(
        archive_cartesian_dipole_derivatives(text + r"1\1\GINC-incomplete", size=6), expected)
    with pytest.raises(ValueError, match="no DipoleDeriv"):
        archive_cartesian_dipole_derivatives(text + archive(), size=6)


@pytest.mark.parametrize("values", ["0,1", ",".join(["nan"] * 18)])
def test_bad_archive_derivatives_fail(values):
    with pytest.raises(ValueError):
        archive_cartesian_dipole_derivatives(archive(values), size=6)


def test_vector_and_nuclear_axes_rotate_together():
    rng = np.random.default_rng(12)
    derivative = rng.normal(size=(3, 9))
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    permutation = np.array([2, 0, 1])
    transformed = transport_cartesian_dipole_derivatives(derivative, permutation, rotation)
    displacement = rng.normal(size=(3, 3))
    target_displacement = displacement[permutation] @ rotation
    np.testing.assert_allclose(transformed @ target_displacement.ravel(),
                               rotation.T @ (derivative @ displacement.ravel()), atol=2e-15)
    inverse = transport_cartesian_dipole_derivatives(transformed, np.argsort(permutation), rotation.T)
    np.testing.assert_allclose(inverse, derivative, atol=2e-15)


def test_replaced_linear_derivative_generates_curvature_terms():
    source = SonicPropertyDerivatives(np.array([[2.]]), np.array([[[3.]]]), np.array([[[[4.]]]]))
    result = linear_matched_basis_transfer(source, np.array([[5.]]), 1.,
        inverse_second=np.array([[[.2]]]), inverse_third=np.array([[[[.3]]]]))
    np.testing.assert_allclose(result.first, [[5.]])
    np.testing.assert_allclose(result.second, [[[4.]]])
    np.testing.assert_allclose(result.third, [[[[7.3]]]])


@pytest.mark.parametrize("permutation,rotation", [([0, 0], np.eye(3)), ([0, 1], -np.eye(3))])
def test_invalid_correspondence_or_rotation_fails(permutation, rotation):
    with pytest.raises(ValueError):
        transport_cartesian_dipole_derivatives(np.zeros((3, 6)), permutation, rotation)
