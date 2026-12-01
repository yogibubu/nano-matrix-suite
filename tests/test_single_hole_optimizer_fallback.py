from types import SimpleNamespace

import numpy as np
import pytest

from matrix_pyscf import reference_precision, single_hole_reference


class StalledPair:
    conv_tol = 1.e-7
    converged = True
    ncas = 2
    nelecas = (2, 1)
    frozen = None
    e_tot = -2.
    e_mcscf = -2.
    e_cas = -.5
    mo_coeff = np.eye(4)
    mo_energy = np.zeros(4)
    ci = np.ones((1, 2))
    norm = 3.8e-5

    def kernel(self, **kwargs):
        pass

    def get_grad(self, **kwargs):
        return np.array([self.norm])

    def newton(self):
        return self

    def compute_pdft_energy_(self):
        pass


def test_single_hole_gauge_stall_uses_exact_determinant_without_forces(monkeypatch):
    pair = StalledPair()
    calls = []

    def optimize(mc, tolerance, cycles):
        assert mc is pair
        calls.append((tolerance, cycles))
        mc.norm = 1.e-8
        mc.converged = True

    monkeypatch.setattr(single_hole_reference, 'optimize_single_hole_determinant', optimize)
    monkeypatch.setattr(reference_precision, '_endpoint_jets',
                        lambda mc: pytest.fail('force budget spent before root stationarity'))
    result = reference_precision._optimize_reference(pair, 1.e-6, 80)
    assert calls == [(1.e-6, 80)]
    assert result['orbital_gradient_norm'] == 1.e-8
    assert result['solver'].startswith('exact single-hole CAS via ROHF')


@pytest.mark.parametrize('attribute,value', [('nelecas', (1, 1)), ('frozen', 1)])
def test_other_variational_spaces_never_use_the_determinant_fallback(
        monkeypatch, attribute, value):
    pair = StalledPair()
    setattr(pair, attribute, value)
    monkeypatch.setattr(single_hole_reference, 'optimize_single_hole_determinant',
                        lambda *args: pytest.fail('different variational problem'))
    with pytest.raises(RuntimeError, match='orbital stationarity'):
        reference_precision._optimize_reference(pair, 1.e-6, 80)


def test_fallback_must_meet_the_original_stationarity_bound(monkeypatch):
    monkeypatch.setattr(single_hole_reference, 'optimize_single_hole_determinant',
                        lambda *args: None)
    with pytest.raises(RuntimeError, match='orbital stationarity'):
        reference_precision._optimize_reference(StalledPair(), 1.e-6, 80)


@pytest.mark.parametrize('cas_shift,pdft_shift', [(1.e-4, 0.), (0., 1.e-4)])
def test_restoration_rejects_a_changed_endpoint_energy(monkeypatch, cas_shift, pdft_shift):
    canonical = SimpleNamespace(
        mo_coeff=np.eye(4), ncore=2, e_mcscf=-2., e_tot=-2.1,
        _scf=SimpleNamespace(get_ovlp=lambda: np.eye(4)))
    pair = SimpleNamespace(
        mo_coeff=np.eye(4), ncore=1, mol=SimpleNamespace(symmetry=False))
    pair.casci = lambda *args, **kwargs: (-2.+cas_shift, -.5, np.ones((1, 2)))

    def energy():
        pair.e_tot = -2.1+pdft_shift

    pair.compute_pdft_energy_ = energy
    monkeypatch.setattr(single_hole_reference, 'canonical_single_orbital_reference',
                        lambda mc: (canonical, {}))
    monkeypatch.setattr(reference_precision, '_single_determinant_reference',
                        lambda *args: None)
    monkeypatch.setattr(single_hole_reference, 'single_hole_seed',
                        lambda *args, **kwargs: (np.eye(4), np.ones((1, 2)), {}))
    with pytest.raises(RuntimeError, match='endpoint energies'):
        single_hole_reference.optimize_single_hole_determinant(pair, 1.e-6, 80)
