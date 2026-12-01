"""Shared finite nuclear bank against explicit complex electronic channels."""
import numpy as np
import pytest

from matrix_trinity import common_vci_operator_lines
from matrix_trinity.common_mode_vci import CommonModeVCI, CommonVCIStates
from matrix_trinity.common_quadratic_modes import joint_quadratic_modes
from matrix_trinity.vibronic_harmonic import ESALCHarmonicState
from matrix_sparks.vibronic import continuum_fc_ht_operator_bank


def setup_bank():
    state = ESALCHarmonicState(np.array([[.02]]), np.eye(1), np.zeros(1), 'bank-test')
    model = CommonModeVCI(joint_quadratic_modes((state, state)), [800.], modal_sizes=[4])
    # Original-chart linear properties expressed as (1, dimensionless q).
    inverse_length = 1 / (model.frame.transform[0, 0]*model.length[0])
    ops = model.linear_properties([1, 0], [[0], [inverse_length]], model.frame.origin)
    basis = np.arange(4)[:, None]
    zero = np.zeros((4, 4))
    states = CommonVCIStates(basis, np.arange(4)*800., (np.eye(4), zero, zero), model.reference_id, {})
    initial = CommonVCIStates(basis, np.array([0.]),
        tuple(w[:, :1] for w in states.wavefunction_orders), model.reference_id, {})
    return model, ops, initial, states


def test_complex_fcht_forms_match_explicit_channels_and_signed_interference():
    _, ops, initial, final = setup_bank()
    rng = np.random.default_rng(73)
    c = rng.normal(size=(3, 7)) + 1j*rng.normal(size=(3, 7))
    h = rng.normal(size=(3, 7, 1)) + 1j*rng.normal(size=(3, 7, 1))
    bank = continuum_fc_ht_operator_bank(c, h)
    result = common_vci_operator_lines(initial, final, ops, bank.forms, electronic_gap_cm=10000.)
    integrals = np.stack([op.sparse_matrix(tuple(map(tuple, final.basis))).toarray()[:, 0] for op in ops])
    fc = c[:, :, None]*integrals[0]
    ht = h[:, :, 0, None]*integrals[1]
    expected = np.stack([(abs(fc)**2).sum(axis=(0, 1)), (abs(ht)**2).sum(axis=(0, 1)),
        (2*(fc*ht.conj()).real).sum(axis=(0, 1)), (abs(fc+ht)**2).sum(axis=(0, 1))])
    assert result['strengths'][:, :, 0] == pytest.approx(expected, abs=1e-12)
    assert result['wavenumbers_cm'][:, 0] == pytest.approx(10000.+np.arange(4)*800.)
    assert not result['diagnostics']['Duschinsky_overlap_used']
    # Arbitrary signed Hermitian forms retain interference between bank members.
    signed = np.array([[[0, 1j], [-1j, -2]]])
    signed_result = common_vci_operator_lines(initial, final, ops, signed, electronic_gap_cm=0.)
    assert signed_result['strengths'][0, 1, 0] == pytest.approx(-1.)
    emission = common_vci_operator_lines(initial, final, ops, bank.forms,
        electronic_gap_cm=-10000., kind='emission')
    assert emission['wavenumbers_cm'][:, 0] == pytest.approx(10000.-np.arange(4)*800.)


def test_bank_rejects_nonhermitian_forms_and_preserves_population_validation():
    _, ops, initial, final = setup_bank()
    with pytest.raises(ValueError, match='Hermitian'):
        common_vci_operator_lines(initial, final, ops, [[[1, 1], [0, 1]]], electronic_gap_cm=0.)
    with pytest.raises(ValueError, match='sum to one'):
        common_vci_operator_lines(initial, final, ops, [np.eye(2)],
            electronic_gap_cm=0., initial_populations=[.5])
