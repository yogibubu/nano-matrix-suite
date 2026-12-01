"""Radiative/IC Sn->S0 adapters: units, coherence, momentum and finite TI/TD."""
import numpy as np
import pytest
from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.common_quadratic_modes import joint_quadratic_modes
from matrix_trinity.common_mode_vci import CommonModeVCI, CommonVCIStates
from matrix_trinity.common_mode_rates import common_vci_radiative_emission_rate,common_vci_nonradiative_rate
from matrix_trinity.vibronic_harmonic import ESALCHarmonicState
from matrix_trinity.vibronic_rates import EINSTEIN_A_FACTOR,GOLDEN_RULE_FACTOR


def setup():
    surface=ESALCHarmonicState(np.array([[(100/HESSIAN_EIGENVALUE_TO_CM)**2]]),np.eye(1),np.zeros(1),'singlet-decay-test')
    model=CommonModeVCI(joint_quadratic_modes((surface,surface)),[100.],modal_sizes=[4])
    basis=np.arange(3)[:,None]
    def states(e,u):return CommonVCIStates(basis,np.array(e),(u,np.zeros_like(u),np.zeros_like(u)),model.reference_id,{})
    return model,states([0.],np.array([[1.],[0.],[0.]])),states([0.,100.,200.],np.eye(3))


def operator(model,constant=0.,q=0.,p=0.):
    transform=model.frame.transform*model.length
    return model.linear_properties([constant],np.array([[q]])@np.linalg.inv(transform),[0.],
        momentum_coefficients_original=np.array([[p]])@transform.T)[0]


def test_radiative_fc_ht_uses_exact_photon_cubic_moment():
    model,initial,final=setup()
    operators=[operator(model,constant=1.),operator(model,q=.1),operator(model)]
    result=common_vci_radiative_emission_rate(initial,final,electronic_gap_cm=-1000.,dipole_operators_au=operators)
    expected=EINSTEIN_A_FACTOR*(1000.**3+.005*900.**3)
    assert result['rate_s_1']==pytest.approx(expected,rel=1e-13)
    assert result['radiative_lifetime_s']==pytest.approx(1/expected)
    assert not result['diagnostics']['broadened_cubic_moment_used']
    short=common_vci_radiative_emission_rate(initial,final,electronic_gap_cm=-50.,dipole_operators_au=operators)
    assert short['rate_s_1']==pytest.approx(EINSTEIN_A_FACTOR*50**3)
    assert short['diagnostics']['excluded_nonpositive_photon_lines']==2


def test_complete_energy_operator_preserves_position_momentum_interference_ti_td():
    model,initial,final=setup();scale=1e-5
    create=operator(model,q=scale,p=-1j*scale)
    annihilate=operator(model,q=scale,p=1j*scale)
    args=dict(electronic_gap_cm=-100.,gaussian_sigma_cm=10.)
    result=common_vci_nonradiative_rate(initial,final,coupling_operators_hartree=[create],**args)
    expected=GOLDEN_RULE_FACTOR*2*scale**2/(10*np.sqrt(2*np.pi))
    assert result['rate_s_1']==pytest.approx(expected,rel=1e-13)
    td=common_vci_nonradiative_rate(initial,final,coupling_operators_hartree=[create],**args,
        method='TD',times_fs=np.arange(16385)*.25)
    assert td['rate_s_1']==pytest.approx(expected,rel=1e-10)
    zero=common_vci_nonradiative_rate(initial,final,coupling_operators_hartree=[annihilate],**args)
    assert zero['rate_s_1']<1e-20
    incoherent=common_vci_nonradiative_rate(initial,final,
        coupling_operators_hartree=[operator(model,q=scale),operator(model,p=-1j*scale)],**args)
    assert incoherent['rate_s_1']==pytest.approx(expected/2)


def test_constant_operators_equal_existing_condon_channels_and_explicit_weights():
    model,initial,final=setup()
    args=dict(electronic_gap_cm=-10.,gaussian_sigma_cm=10.,channel_weights=[.2,.7])
    old=common_vci_nonradiative_rate(initial,final,coupling_hartree=[1e-5,2e-5j],**args)
    new=common_vci_nonradiative_rate(initial,final,
        coupling_operators_hartree=[operator(model,constant=1e-5),operator(model,constant=2e-5j)],**args)
    assert new['rate_s_1']==pytest.approx(old['rate_s_1'],rel=1e-13)
    assert not new['lines']['diagnostics']['channel_weights_normalized']
    with pytest.raises(ValueError,match='either'):
        common_vci_nonradiative_rate(initial,final,coupling_hartree=[1e-5],coupling_operators_hartree=[],**args)
    with pytest.raises(ValueError,match='three'):
        common_vci_radiative_emission_rate(initial,final,electronic_gap_cm=-10.,dipole_operators_au=[])
    with pytest.raises(ValueError,match='momentum'):
        model.linear_properties([0.],[[0.]],[0.],momentum_coefficients_original=[[1.,2.]])


def test_operator_units_are_not_inferred_from_missing_inputs():
    model,initial,final=setup()
    with pytest.raises(ValueError,match='CommonVCIProperty'):
        common_vci_radiative_emission_rate(initial,final,electronic_gap_cm=-1000.,dipole_operators_au=[None]*3)
    with pytest.raises(ValueError,match='real'):
        common_vci_nonradiative_rate(initial,final,electronic_gap_cm=-100.,gaussian_sigma_cm=10.,
                                    coupling_hartree=[1e-5],channel_weights=[1j])
