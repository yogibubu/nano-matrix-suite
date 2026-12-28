"""Numerical compatibility at the scientific merge boundaries."""
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path
import hashlib
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def main_rotor():
    name = "_matrix_reference_main_rotor"
    module = module_from_spec(spec_from_loader(name, loader=None))
    raw = (ROOT / 'tests/reference/rotor_main_df97fb4.py').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == 'e10ef72664355eef0a1b901606d5945e0947f480022ea30093bf5e68d109bca6'
    source = raw.decode('utf-8')
    sys.modules[name] = module
    try:
        exec(compile(source, "<pinned main rotor>", "exec"), module.__dict__)
        yield module
    finally:
        sys.modules.pop(name, None)


@pytest.mark.parametrize("reduction", ["A", "S"])
@pytest.mark.parametrize("representation", ["Ir", "IIr", "IIIr", "Il", "IIl", "IIIl"])
def test_extended_rotor_preserves_main_quartic_and_sextic_hamiltonian(main_rotor, reduction, representation):
    from matrix_rovib import native_rotor
    fields = dict(A_MHz=10000., B_MHz=5000., C_MHz=3000.,
                  quartic_MHz=(.03, -.04, .02, .001, -.002),
                  sextic_MHz=(1e-6, -2e-6, 3e-6, -4e-6, 5e-6, -6e-6, 7e-6),
                  reduction=reduction, representation=representation)
    old = main_rotor.NativeRotorParameters(**fields)
    new = native_rotor.NativeRotorParameters(**fields)
    for j in range(7):
        before = main_rotor.rotational_hamiltonian(old, j)
        after = native_rotor.rotational_hamiltonian(new, j)
        np.testing.assert_allclose(after, before, atol=1e-9, rtol=1e-13)
        np.testing.assert_allclose(np.linalg.eigvalsh(after), np.linalg.eigvalsh(before), atol=1e-8)


@pytest.mark.parametrize("shape,dimensions", [((7,), 1), ((4, 5), 2)])
def test_vectorized_lam_mass_metric_preserves_atomwise_reference(shape, dimensions):
    from matrix_dvr.lam_metric import _mass_metric
    rng = np.random.default_rng(723)
    masses = np.array([12., 1., 16., 14.])
    geometry = rng.normal(size=shape+(4, 3))
    tangents = rng.normal(size=shape+(4, dimensions, 3))
    inertia, coupling, internal = _mass_metric(masses, geometry, tangents)
    for index in np.ndindex(shape):
        r, d = geometry[index], tangents[index]
        expected_inertia = sum(m*(v@v*np.eye(3)-np.outer(v, v)) for m, v in zip(masses, r))
        np.testing.assert_allclose(inertia[index], expected_inertia, atol=1e-12)
        np.testing.assert_allclose(coupling[index], np.einsum("i,ima->am", masses, np.cross(r[:, None, :], d)), atol=1e-12)
        np.testing.assert_allclose(internal[index], np.einsum("i,ima,ina->mn", masses, d, d), atol=1e-12)


def test_qim_step_size_compatibility_uses_canonical_displacement_budget():
    from types import SimpleNamespace
    from matrix_link.qim_optimizer import optimize_constrained_qim, TransitionVectorContract

    class HarmonicSession:
        def evaluate(self, xyz):
            return SimpleNamespace(energy_hartree=float(np.sum(xyz**2)/2),
                                   gradient_hartree_per_bohr=xyz.reshape(-1)/1.8897261246257702)

    vector = np.array([1., 0., 0.])
    contract = TransitionVectorContract(vector, -100.)
    kwargs = dict(session=HarmonicSession(), reference_coordinates_angstrom=np.array([[0., .2, -.1]]),
                  contract=contract, q_values=[0., .1])
    old = optimize_constrained_qim(**kwargs, step_size=.1)
    new = optimize_constrained_qim(**kwargs, trust_radius=.1)
    for a, b in zip(old.points, new.points):
        assert a.converged and b.converged
        np.testing.assert_allclose(a.coordinates_angstrom, b.coordinates_angstrom)
        assert a.coordinates_angstrom[0, 0] == pytest.approx(a.q_im)
    with pytest.raises(ValueError, match="conflicting"):
        optimize_constrained_qim(**kwargs, step_size=.1, trust_radius=.2)
