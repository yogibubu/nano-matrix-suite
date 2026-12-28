"""Spin-tangent and Stoll-derivative checks without electronic jobs.

Run with the research PySCF environment. Production nuclear finite differences
are independently recorded by verify_mc_pbe_gradients.py, not replaced here.
"""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

pytest.importorskip('pyscf.mcpdft')
from pyscf import fci

_RESEARCH = Path(__file__).resolve().parents[1]/'examples/indole_mcpdft/mr_benchmarks'
sys.path.insert(0, str(_RESEARCH))
from mc_pbe_gradients import (_singlet_project, index, index_ci_derivative,
                              kos_data, kos_ci_derivative, stoll_eval_xc)
from build_indole_surface_comparison import match_modes


def test_four_electron_singlet_ci_derivatives():
    rng = np.random.default_rng(62524)
    # Eightfold ERI symmetry, independent of any MC implementation.
    raw = rng.normal(size=(4, 4, 4, 4))
    eri = raw+raw.transpose(1, 0, 2, 3)
    eri = eri+eri.transpose(0, 1, 3, 2)
    eri = (eri+eri.transpose(2, 3, 0, 1))/8
    ref = SimpleNamespace(ncas=4, nelecas=(2, 2))
    c = _singlet_project(rng.normal(size=(6, 6)), 4, (2, 2))
    c /= np.linalg.norm(c)
    direction = _singlet_project(rng.normal(size=c.shape), 4, (2, 2))
    direction -= np.vdot(c, direction)*c
    direction /= np.linalg.norm(direction)
    assert abs(fci.spin_op.spin_square(c, 4, (2, 2))[0]) < 1e-12
    np.testing.assert_allclose(_singlet_project(c, 4, (2, 2)), c, atol=1e-12)
    step = 1e-5
    ends = []
    for sign in [-1, 1]:
        z = c+sign*step*direction; z /= np.linalg.norm(z); ends.append(z)
    for function, gradient in [(lambda z: kos_data(ref, z, eri)[0],
                                 kos_ci_derivative(ref, c, eri)),
                                (lambda z: index(ref, z), index_ci_derivative(ref, c))]:
        difference = (function(ends[1])-function(ends[0]))/(2*step)
        assert abs(difference-np.vdot(gradient, direction)) < 1e-8
        assert abs(np.vdot(gradient, c)) < 1e-12
        assert abs(fci.spin_op.spin_square(gradient, 4, (2, 2))[0]) < 1e-10


def test_stoll_spin_swap_and_polarized_limit():
    evaluate = stoll_eval_xc(.8, .8, 2/3)
    rho = np.array([[[.3, .4], [.04, .02], [.01, .01], [.02, .03]],
                    [[.2, 0.], [-.03, 0.], [.02, 0.], [.01, 0.]]])
    value, potential, _, _ = evaluate(None, rho)
    swapped, other, _, _ = evaluate(None, rho[::-1])
    np.testing.assert_allclose(value, swapped, atol=1e-13)
    np.testing.assert_allclose(potential[0], other[0][:, ::-1], atol=1e-13)
    np.testing.assert_allclose(potential[1], other[1][:, ::-1], atol=1e-13)
    assert np.all(np.isfinite(value))
    assert all(np.all(np.isfinite(x)) for x in potential[:2])
    with pytest.raises(NotImplementedError):
        evaluate(None, rho, deriv=2)


def test_mode_comparison_preserves_rotation_phase_and_permutation():
    masses = np.array([12., 14., 1.])
    first = np.eye(9)[:3].reshape(3, 3, 3)/np.sqrt(masses)[None, :, None]
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    second = (first[[2, 0, 1]]@rotation.T)*np.array([-1., 1., -1.])[:, None, None]
    order, overlaps = match_modes(first, second, masses, rotation)
    np.testing.assert_array_equal(order, [1, 2, 0])
    np.testing.assert_allclose(abs(overlaps[np.arange(3), order]), 1., atol=1e-14)
