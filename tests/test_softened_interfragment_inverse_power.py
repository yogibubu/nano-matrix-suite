import numpy as np

from matrix_zaff.interfragment_inverse_power import InterfragmentInversePower


def test_regularized_inverse_power_jet_collision_tail_and_roundtrip():
    field = InterfragmentInversePower(((0, 1),), (0,), [[-.01, -.003, .006, .01]],
        provenance='regularized analytic pair', softening_angstrom=.8)
    xyz = np.array([[0., .1, 0.], [2.6, -.3, .2]])
    e, g, h = field.cartesian_jet(xyz)
    step = 1.e-4
    directions = np.eye(6)*step
    fdg = np.array([(field((xyz.ravel()+v).reshape(1, 2, 3))[0]
                    - field((xyz.ravel()-v).reshape(1, 2, 3))[0])/(2*step)
                   for v in directions])*.529177210903
    fdh = np.array([(field.cartesian_jet((xyz.ravel()+v).reshape(2, 3))[1]
                    - field.cartesian_jet((xyz.ravel()-v).reshape(2, 3))[1])/(2*step)
                   for v in directions]).T*.529177210903
    np.testing.assert_allclose(g, fdg, atol=2.e-9)
    np.testing.assert_allclose(h, fdh, atol=2.e-9)
    np.testing.assert_allclose(field.gradient_design(xyz[None])[0]@field.coefficients_hartree.ravel(), g)
    collision = field.cartesian_jet(np.zeros((2, 3)))
    assert collision[0] > 0
    np.testing.assert_array_equal(collision[1], np.zeros(6))
    assert np.all(np.isfinite(collision[2]))
    far = np.array([[[0., 0., 0.], [1.e6, 0., 0.]]])
    np.testing.assert_allclose(field(far)[0]/(3.e-6)**4, -.01, rtol=1.e-9)
    assert field.radial_shape_certificate()['passed']
    restored = InterfragmentInversePower.from_dict(field.to_dict())
    assert restored.potential_id == field.potential_id
    np.testing.assert_array_equal(restored(xyz[None]), field(xyz[None]))


def test_regularization_rejects_collision_well_in_shape_check():
    field = InterfragmentInversePower(((0, 1),), (0,), [[-.01, -.003, .006, .01]],
        provenance='overly soft collision', softening_angstrom=10.)
    assert not field.radial_shape_certificate()['passed']
    assert field.radial_shape_certificate()['groups'][0]['positive_stationary_count'] == 0
