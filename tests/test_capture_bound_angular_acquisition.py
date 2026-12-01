import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from matrix_architect.capture_acquisition import select_bound_angular_pairs


def observations():
    xyz = np.array([[[0., 0., 0.], [2., 0., 0.], [2., 1., 0.]],
                    [[0., 0., 0.], [3., 0., 0.], [3., 1., 0.]],
                    [[0., 0., 0.], [4., 0., 0.], [4., 1., 0.]]])
    gradient = np.zeros_like(xyz)
    model = np.zeros_like(xyz)
    model[:, 1, 2] = .01
    model[:, 2, 2] = -.01
    return xyz, np.array([-.01, -.02, -.03]), gradient, model


def choose(x, e, g, mg, **extra):
    options = dict(masses_amu=[12., 16., 1.], rotating_atoms=[1, 2],
                   domain_ids=[0, 1, 0], required_domains=[0, 1],
                   domain_owner=lambda z: int(z[1, 0] > 2.5),
                   validation_indices=[2], binding_cutoff_hartree=-.001)
    options.update(extra)
    return select_bound_angular_pairs(x, e, g, mg, **options)


def test_preserves_rigid_fragment_and_covaries_with_frame():
    x, e, g, mg = observations()
    first = choose(x, e, g, mg)
    rotation = Rotation.from_rotvec([.3, -.2, .7]).as_matrix()
    shift = np.array([4., -2., 1.])
    second = choose(x@rotation+shift, e, g@rotation, mg@rotation,
                    domain_owner=lambda z: int(((z-shift)@rotation.T)[1, 0] > 2.5))
    for a, b in zip(first, second):
        assert a.source_index == b.source_index
        np.testing.assert_allclose(a.geometries_angstrom@rotation+shift,
                                   b.geometries_angstrom, atol=1.e-13)
        for displaced in a.geometries_angstrom:
            assert np.linalg.norm(displaced[1]-displaced[2]) == pytest.approx(1.)
            np.testing.assert_allclose(displaced[0], x[a.source_index, 0])
            np.testing.assert_allclose(np.average(displaced[1:], axis=0, weights=[16, 1]),
                                       a.center_angstrom, atol=1.e-14)


def test_excluded_targets_cannot_choose_center_or_direction():
    x, e, g, mg = observations()
    before = choose(x, e, g, mg)
    e[2] = -1000.
    g[2] = 1.e6
    mg[2] = -1.e6
    after = choose(x, e, g, mg)
    assert [a.source_index for a in after] == [0, 1]
    for a, b in zip(before, after):
        np.testing.assert_array_equal(a.geometries_angstrom, b.geometries_angstrom)


def test_step_respects_linear_budget_and_native_owner():
    x, e, g, mg = observations()
    g[:, 1, 2] = 2.
    mg += g
    result = choose(x, e, g, mg)
    for a in result:
        assert a.angle_radian < np.pi/18
        assert np.max(abs(a.linear_energy_estimates_hartree-e[a.source_index])) <= .5*abs(e[a.source_index])
    with pytest.raises(ValueError, match='no qualified bound angular pair'):
        choose(x, e, g, mg, domain_owner=lambda z: 99)
