"""Independent physical and derivative checks for the explicit pair backend."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from matrix_engines.exppe_gaussian import (
    BOHR_ANGSTROM, ExpPEGaussianBackend, ExpPEGaussianModel,
    exppe_value_derivative, gaussian_coulomb,
    site_weights_from_rigid_pivots,
)
from matrix_engines.potential import DerivativeOrder, PotentialSystem, evaluate_session


def model(polarizable=True, virtual=True):
    weights = np.eye(4)
    if virtual:
        # A site beyond an atom along a bond; maps include negative weights.
        weights = np.vstack((weights, [1.3, -.3, 0, 0], [0, 0, 1.2, -.2]))
    n = len(weights)
    return ExpPEGaussianModel(('O', 'H', 'O', 'H'), [0, 0, 1, 1],
        [-.4, .4, -.3, .3] if not virtual else [-.2, .4, -.1, .3, -.2, -.2],
        np.full(n, .4), [[0, 2, 0], [1, 2, 1]], [.0004, .0001], [3., 2.], [12., 10.],
        hardness_hartree=np.full(n, .3) if polarizable else None, site_atom_weights=weights)


def geometry():
    return np.array([[0., 0, 0], [.8, .4, 0], [3.1, .5, .3], [3.8, .2, .7]])


def test_published_exppe_minimum_and_derivative():
    eps, rm, alpha = .003, 3.2, 12.
    value, slope = exppe_value_derivative(rm, eps, rm, alpha)
    assert float(value) == pytest.approx(-eps)
    assert float(slope) == pytest.approx(0., abs=1e-14)
    r = np.linspace(2.4, 8, 41); h = 1e-5
    finite = (exppe_value_derivative(r+h, eps, rm, alpha)[0]-exppe_value_derivative(r-h, eps, rm, alpha)[0])/(2*h)
    np.testing.assert_allclose(finite, exppe_value_derivative(r, eps, rm, alpha)[1], rtol=2e-8, atol=1e-12)


def test_gaussian_contact_limit_far_limit_and_derivative():
    r = np.array([0., 1e-9, .0008, .2, 3., 100.])
    value, slope_over_r = gaussian_coulomb(r, .4, .3)
    beta = 1/np.sqrt(2*(.4**2+.3**2))
    assert value[0] == pytest.approx(2*beta*BOHR_ANGSTROM/np.sqrt(np.pi))
    assert slope_over_r[0] == pytest.approx(-4*beta**3*BOHR_ANGSTROM/(3*np.sqrt(np.pi)))
    assert value[-1] == pytest.approx(BOHR_ANGSTROM/r[-1])
    h = 1e-6
    for rr in r[2:]:
        finite = (gaussian_coulomb(rr+h, .4, .3)[0]-gaussian_coulomb(rr-h, .4, .3)[0])/(2*h)
        assert float(finite) == pytest.approx(float(gaussian_coulomb(rr, .4, .3)[1]*rr), abs=3e-10)


@pytest.mark.parametrize('polarizable', [False, True])
@pytest.mark.parametrize('virtual', [False, True])
def test_analytic_cartesian_gradient_and_conservation(polarizable, virtual):
    field = model(polarizable, virtual); x = geometry(); e, g = field.cartesian_energy_gradient(x)
    for i in range(x.size):
        delta = np.zeros_like(x); delta.flat[i] = 1e-5*BOHR_ANGSTROM
        finite = (field((x+delta)[None])[0]-field((x-delta)[None])[0])/(2e-5)
        assert finite == pytest.approx(g.flat[i], abs=2e-10, rel=2e-7)
    np.testing.assert_allclose(g.sum(0), 0., atol=1e-14)
    np.testing.assert_allclose(np.cross(x, g).sum(0), 0., atol=1e-14)
    assert np.isfinite(e)


def test_variational_polarization_charge_constraints_and_separation():
    field = model(); x = geometry()
    e, _, charges, parts = field.evaluate_arrays(x[None])
    assert parts['polarization'][0] < -1e-8
    assert parts['charge_response_residual'][0] < 1e-13
    assert e[0] < model(False)(x[None])[0]
    for f in (0, 1):
        ix = field._site_fragment_ids == f
        assert sum(charges[0, ix]) == pytest.approx(sum(field.charges_e[ix]), abs=1e-14)
    far = x.copy(); far[2:] += [1e4, 0, 0]
    _, _, fq, fp = field.evaluate_arrays(far[None])
    np.testing.assert_allclose(fq[0], field.charges_e, atol=1e-11)
    assert abs(fp['polarization'][0]) < 1e-20


def test_translation_rotation_batch_and_serialization():
    field = model(); x = geometry()
    from scipy.spatial.transform import Rotation
    rotation = Rotation.from_rotvec([.2, -.3, .4]).as_matrix()
    moved = x@rotation.T+[1., 3., -2.]
    e, g = field.cartesian_energy_gradient(x); ee, gg = field.cartesian_energy_gradient(moved)
    assert ee == pytest.approx(e, abs=1e-14)
    np.testing.assert_allclose(gg, g@rotation.T, atol=1e-14)
    replay = ExpPEGaussianModel.from_dict(json.loads(json.dumps(field.to_dict())))
    assert replay.potential_id == field.potential_id
    energies, gradients, _, _ = replay.evaluate_arrays(np.array([x, moved]))
    np.testing.assert_allclose(energies, [e, ee], atol=1e-14)
    np.testing.assert_allclose(gradients, [g, gg], atol=1e-14)


def test_backend_contract_and_energy_only_does_not_compute_gradient(monkeypatch):
    field = model(); system = PotentialSystem(field.atoms)
    session = ExpPEGaussianBackend().prepare(system, options={'parameters': field})
    original = field.evaluate_arrays
    def checked(x, *, gradient=True):
        assert not gradient
        return original(x, gradient=gradient)
    monkeypatch.setattr(field, 'evaluate_arrays', checked)
    result = evaluate_session(session, geometry(), derivative_order=DerivativeOrder.ENERGY)
    assert result.gradient_hartree_per_bohr is None
    assert session.capabilities.polarization
    with pytest.raises(ValueError, match='does not support'):
        evaluate_session(session, geometry(), derivative_order=DerivativeOrder.HESSIAN)


def test_invalid_site_maps_and_parameters_rejected():
    record = model().to_dict(); record['site_atom_weights'][4][0] = 1.2
    with pytest.raises(ValueError, match='summing to one'): ExpPEGaussianModel.from_dict(record)
    record = model().to_dict(); record['site_atom_weights'][4] = [.5, 0, .5, 0]
    with pytest.raises(ValueError, match='one fragment'): ExpPEGaussianModel.from_dict(record)
    record = model().to_dict(); record['hardness_hartree'][0] = -1
    with pytest.raises(ValueError, match='hardness'): ExpPEGaussianModel.from_dict(record)


def test_normal_package_import_and_evaluation_without_force_field_packages():
    # A fresh interpreter checks the real matrix_engines package initializer.
    script = '''
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in ('matrix_zaff', 'matrix_architect'):
   raise ImportError('force-field package deliberately unavailable')
sys.meta_path.insert(0, Block())
from matrix_engines.exppe_gaussian import ExpPEGaussianModel
f=ExpPEGaussianModel(('H','H'),[0,1],[1,-1],[.4,.4],[],[],[],[])
assert f([[[0,0,0],[3,0,0]]])[0]<0
assert not any(k.startswith(('matrix_zaff','matrix_architect')) for k in sys.modules)
print('independent import and evaluation passed')
'''
    result = subprocess.run([sys.executable, '-c', script], env=os.environ.copy(), text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_shared_off_plane_pivot_geometry_moves_rigidly_and_rejects_undefined_axis():
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [4, 0, 0], [5, 0, 0]], float)
    fragments = [0, 0, 0, 0, 1, 1]
    pivots = np.array([[-.2, -.3, .4], [3.8, 0, 0]])
    weights = site_weights_from_rigid_pivots(reference, fragments, pivots, [0, 1])
    np.testing.assert_allclose(weights@reference, pivots, atol=1e-14)
    from scipy.spatial.transform import Rotation
    rotation = Rotation.from_rotvec([.2, .4, -.1]).as_matrix()
    np.testing.assert_allclose(weights@(reference@rotation.T+3), pivots@rotation.T+3, atol=1e-14)
    with pytest.raises(ValueError, match='affine span'):
        site_weights_from_rigid_pivots(reference, fragments, [[4, 1, 0]], [1])


def test_energy_path_avoids_pair_derivatives(monkeypatch):
    import matrix_engines.exppe_gaussian as module
    field = model(); x = geometry()
    expected = field.cartesian_energy_gradient(x)[0]
    def forbidden(*args, **kwargs):
        raise AssertionError('radial derivative requested on energy-only path')
    original = module.gaussian_coulomb
    def gaussian_checked(*args, **kwargs):
        assert kwargs.get('derivative') is False
        return original(*args, **kwargs)
    monkeypatch.setattr(module, 'exppe_value_derivative', forbidden)
    monkeypatch.setattr(module, 'gaussian_coulomb', gaussian_checked)
    assert field(x[None])[0] == pytest.approx(expected, abs=1e-14)


def test_double_exponential_minimum_shape_and_cartesian_gradient():
    from matrix_engines.exppe_gaussian import double_exponential_value_derivative
    epsilon, rmin, alpha, beta = .003, 3.2, 15., 5.3
    e, d = double_exponential_value_derivative(rmin, epsilon, rmin, alpha, beta)
    assert float(e) == pytest.approx(-epsilon)
    assert float(d) == pytest.approx(0., abs=1e-14)
    h = 1e-4
    curvature = (double_exponential_value_derivative(rmin+h, epsilon, rmin, alpha, beta)[1]
                 -double_exponential_value_derivative(rmin-h, epsilon, rmin, alpha, beta)[1])/(2*h)
    assert float(curvature) == pytest.approx(epsilon*alpha*beta/rmin**2, rel=1e-6)
    record = model().to_dict(); record.update(radial_form='double-exponential', beta=[5., 4.])
    field = ExpPEGaussianModel.from_dict(record); x = geometry(); e, g = field.cartesian_energy_gradient(x)
    assert field(x[None])[0] == pytest.approx(e, abs=1e-14)
    for i in range(x.size):
        delta = np.zeros_like(x); delta.flat[i] = 1e-5*BOHR_ANGSTROM
        finite = (field((x+delta)[None])[0]-field((x-delta)[None])[0])/(2e-5)
        assert finite == pytest.approx(g.flat[i], abs=2e-10)
    replay = ExpPEGaussianModel.from_dict(field.to_dict())
    assert replay.potential_id == field.potential_id
    bad = field.to_dict(); bad['beta'][0] = bad['alpha'][0]
    with pytest.raises(ValueError, match='alpha > beta'): ExpPEGaussianModel.from_dict(bad)
