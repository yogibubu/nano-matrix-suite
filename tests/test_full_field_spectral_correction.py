import numpy as np
import pytest
from matrix_trinity.joint_spectral_tail import BoundedPairSpectralCorrection,pair_spectral_residual,anchor_pair_spectrum
from matrix_kinetics.spectral_replay import shift_canonical_channel_integrals
from matrix_kinetics.molecular_qualification import run_molecular_qualification


def spectrum():
    i,j=np.indices((10,10));one=np.array([100*np.arange(10),150*np.arange(10)])
    higher=.01*i*(i-1)*(i-2)*j
    raw=one[0,:,None]+one[1,None,:]+3*i+4*j+2*i*(i-1)+5*j*(j-1)+7*i*j+higher
    return raw,one,higher


def test_residual_removes_common_quadratic_once_and_matches_resident_anchors():
    raw,one,higher=spectrum();r=pair_spectral_residual(raw,one)
    np.testing.assert_allclose(r['residual_cm'],higher,atol=1e-12)
    old=anchor_pair_spectrum(raw,one,one,8.)['levels_cm'];i,j=np.indices(raw.shape)
    np.testing.assert_allclose(old,one[0,:,None]+one[1,None,:]+8*i*j+higher,atol=1e-12)


def test_full_field_residual_is_bounded_preserves_all_low_states_and_minorant():
    raw,one,higher=spectrum();c=BoundedPairSpectralCorrection.from_spectrum((1,3),raw,one)
    n=np.array([[a,0,0,0]for a in range(4)]+[[0,3,0,4],[0,3000,0,4000],[0,9,0,9]])
    e=c.evaluate(n)
    np.testing.assert_allclose(e[:4],0,atol=1e-12)
    assert e[-1]==e[-2]
    np.testing.assert_allclose(e[-3:],higher[[3,9,9],[4,9,9]],atol=1e-12)
    assert c.minimum_linear_bound([100.,200.,300.,400.])==0
    assert not c.residual_cm.flags.writeable


@pytest.mark.parametrize('modes',[(0,0),(-1,2),(True,2),(0,1,2)])
def test_invalid_pair_modes_rejected(modes):
    with pytest.raises(ValueError):BoundedPairSpectralCorrection(modes,np.zeros((4,4)))


def test_invalid_low_anchors_or_states_not_silently_repaired():
    r=np.zeros((4,4));r[1,1]=.1
    with pytest.raises(ValueError,match='anchors'):BoundedPairSpectralCorrection((0,1),r)
    c=BoundedPairSpectralCorrection((0,1),np.zeros((4,4)))
    with pytest.raises(ValueError):c.evaluate([[.5,1.]])
    with pytest.raises(ValueError):c.evaluate([[0,-1]])
    with pytest.raises(ValueError):c.minimum_linear_bound([100.,-1.])


def test_rigid_canonical_replay_matches_independent_shifted_integrals():
    from scipy.integrate import quad
    from scipy.special import expit
    beta=np.array([.002,.004,.008]);delta=np.array([-3.,7.]);end=np.array([10.,15.])
    def integral(threshold,shift,b):
        return quad(lambda E:expit((E-shift-25)/8)*np.exp(-b*E),threshold+shift,np.inf,epsabs=1e-10)[0]
    old=np.array([[integral(x,0,b)for b in beta]for x in end])
    expected=np.array([[integral(x,d,b)for b in beta]for x,d in zip(end,delta)])
    actual=shift_canonical_channel_integrals(old,delta,beta,endpoint_thresholds_cm=end,fixed_floor_cm=0.)
    np.testing.assert_allclose(actual,expected,rtol=2e-12)
    channels=np.stack([old,2*old],axis=1)
    np.testing.assert_allclose(shift_canonical_channel_integrals(channels,delta,beta,endpoint_thresholds_cm=end,fixed_floor_cm=0.)[:,1],2*actual)


def test_floor_crossing_rejects_replay_instead_of_dropping_weight():
    with pytest.raises(ValueError,match='recomputed'):
        shift_canonical_channel_integrals([[1.]],[-2.],[.1],endpoint_thresholds_cm=[1.],fixed_floor_cm=0.)
    with pytest.raises(ValueError,match='recomputed'):
        shift_canonical_channel_integrals([[1.]],[2.],[.1],endpoint_thresholds_cm=[-1.],fixed_floor_cm=0.)


def request():
    rates=[[1.,2.],[3.,4.]]
    return dict(schema='matrix.kinetics.spectral_qualification_request.v1',temperatures_K=[200.,300.],rates=rates,
        units='s^-1',physical_model='fixed acquired full field plus bounded pair residual',
        evidence=dict(fitted_domain_lower_well_free=True,maximum_reserved_fit_error_cm=2.,minimum_metric_eigenvalue_cm=100.,
            minimum_selected_state_overlap=.95,minimum_full_energy_linear_bound_cm=0.),
        rate_controls=dict(table=rates,basis=rates,state_transport=rates),source_sha256={'frozen_input':'a'*64})


def test_general_qualification_is_stagewise_and_not_absolute_accuracy():
    r=request();q=run_molecular_qualification(r)
    assert q['qualified'] and all(q['gates'].values())
    assert not q['absolute_molecular_accuracy_assessed'] and not q['full_molecular_spectrum_validated']
    r['rate_controls']['table']=[[1.,2.],[3.,5.]]
    q=run_molecular_qualification(r)
    assert not q['qualified'] and not q['gates']['table'] and q['gates']['fit']


@pytest.mark.parametrize('gate',['fit','potential_domain','metric','state_assignment','full_energy_bound','provenance','table','basis','state_transport'])
def test_each_missing_evidence_blocks_promotion(gate):
    r=request()
    fields={'potential_domain':'fitted_domain_lower_well_free','fit':'maximum_reserved_fit_error_cm','metric':'minimum_metric_eigenvalue_cm',
        'state_assignment':'minimum_selected_state_overlap','full_energy_bound':'minimum_full_energy_linear_bound_cm'}
    if gate in fields:r['evidence'].pop(fields[gate])
    elif gate=='provenance':r['source_sha256']={}
    else:r['rate_controls'].pop(gate)
    q=run_molecular_qualification(r)
    assert not q['qualified'] and not q['gates'][gate]


def test_additional_paired_control_has_its_own_common_reference():
    r=request();r['rate_controls']['state_cohort']=dict(candidate_rates=[[2.,4.],[6.,8.]],reference_rates=[[2.,4.],[6.,8.]])
    q=run_molecular_qualification(r)
    assert q['qualified'] and q['rate_control_maxima']['state_cohort']==0.
    r['rate_controls']['state_cohort']['candidate_rates'][1][1]=9.
    q=run_molecular_qualification(r)
    assert not q['qualified'] and not q['gates']['state_cohort']
