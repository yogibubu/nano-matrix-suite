import numpy as np
from numpy.testing import assert_allclose

from matrix_architect.native_pic_field import NativePicPoint
from matrix_architect.zaff_reactive import (
    PartitionedZAFFResidual, normalized_contact_weight_jet,
)


class Quadratic:
    atoms = ('H',)

    def __init__(self, offset, center):
        self.offset, self.center = offset, np.asarray(center)

    def __call__(self, x):
        v = np.asarray(x).ravel()-self.center
        return NativePicPoint(self.offset+v@v/2, v, np.eye(3))


def weights(x):
    v = np.asarray(x).ravel()
    centers = np.array([[1., 0, 0], [-1., 0, 0]])
    delta = v-centers
    return normalized_contact_weight_jet(
        (delta*delta).sum(1), 2*delta, np.array([2*np.eye(3)]*2), width=.3)


def test_full_blend_and_switch_hessian():
    field = PartitionedZAFFResidual(Quadratic(1., [0, 0, 0]),
                                   [Quadratic(-.2, [1, .2, 0]),
                                    Quadratic(-.3, [-1, -.1, 0])], weights)
    for v in ([0., .1, .2], [.2, -.2, .1], [-.2, .3, 0]):
        v = np.array(v)
        point = field(v)
        step = 1.e-5
        for i in range(3):
            dx = np.eye(3)[i]*step
            plus, minus = field(v+dx), field(v-dx)
            assert_allclose(point.gradient_hartree_per_bohr[i],
                            (plus.energy_hartree-minus.energy_hartree)/(2*step), atol=2.e-8)
            assert_allclose(point.hessian_hartree_per_bohr2[:, i],
                            (plus.gradient_hartree_per_bohr-minus.gradient_hartree_per_bohr)/(2*step), atol=2.e-7)
        jet = weights(v)
        assert_allclose(jet.values.sum(), 1.)
        assert_allclose(jet.gradient_per_bohr.sum(0), 0., atol=1.e-14)
        assert_allclose(jet.hessian_per_bohr2.sum(0), 0., atol=1.e-13)
    assert not field.metadata['physical_field_qualified']
