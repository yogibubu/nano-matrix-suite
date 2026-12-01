"""Path-refinement public surface API, independent of old ZAFF internals."""
import numpy as np
import pytest

from matrix_architect.irc_hessian_refinement import (
    IRCChartJet, IRCTransverseRefinedZAFF, ProtectedIRCCurve,
)
from matrix_architect.model import ArchitectEvaluation


def model():
    class Parent:
        atoms = ('H',)

        def __call__(self, x):
            x = np.asarray(x).ravel()
            return ArchitectEvaluation(float(x@x/2), x, np.eye(3), ('energy', 'gradient', 'hessian'))

    def chart(x):
        return IRCChartJet(np.asarray(x).ravel()[:2], np.eye(3)[:2], np.zeros((2, 3, 3)))

    class Window:
        value = 1.
        gradient_per_bohr = np.zeros(3)
        hessian_per_bohr2 = np.zeros((3, 3))

    positions = [-1., -.5, 0., .5, 1.]
    return IRCTransverseRefinedZAFF(Parent(), chart,
        ProtectedIRCCurve(positions, np.zeros((5, 1)), protected_indices=[0, 2, 4]),
        ProtectedIRCCurve(positions, np.zeros((5, 1, 1)), protected_indices=[0, 2, 4]),
        lambda x: Window(), transverse_radius=1.)


def test_surface_interface_and_batch_energies():
    field = model()
    x = np.array([[.2, .1, -.1]])
    e, g = field.energy_gradient(x)
    assert e == pytest.approx(.03)
    np.testing.assert_array_equal(g, x.ravel())
    np.testing.assert_array_equal(field.energy_gradient_vectorized(x)[1], g)
    np.testing.assert_allclose(field.energies([x, 2*x], batch_size=1), [.03, .12])


def test_surface_batch_rejects_invalid_arguments():
    field = model()
    for batch_size in (0, True, 1.5):
        with pytest.raises(ValueError):
            field.energies(np.zeros((2, 1, 3)), batch_size=batch_size)
    with pytest.raises(ValueError):
        field.energies(np.zeros((2, 3)))
