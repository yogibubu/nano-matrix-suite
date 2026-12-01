"""Low GVPT2 replacement, finite high model, exact/WL counts and safeguards."""
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.special import logsumexp
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
from matrix_kinetics.mixed_transverse import MixedTransverseModel,mixed_from_gvpt2,mixed_transverse_partition,occupation_shells
from matrix_kinetics.rates import HC_OVER_KB_CM_K


def fixture_model():
    high=HDCPolynomialEnergy(321.,[100.,200.],[[.3,.1],[.1,.4]],coordinate_id='shared')
    states=np.array(list(occupation_shells(2,4)))
    low_energies=high.energies(states)-321.
    a=np.flatnonzero(np.all(states==[2,0],axis=1))[0]
    b=np.flatnonzero(np.all(states==[0,1],axis=1))[0]
    # Exact Fermi polyad split; labels only enumerate two replaced basis states.
    low_energies[a]=190.;low_energies[b]=210.
    result=SimpleNamespace(states=tuple(map(tuple,states)),energies_cm=low_energies,
                           blocks=({'indices':(a,b)},))
    return mixed_from_gvpt2(high,result,low_max_total_quanta=1,max_total_quanta=8)


def test_polyad_closure_and_exact_partition_no_double_count():
    model=fixture_model()
    assert (2,0) in map(tuple,model.low_basis_states)
    assert len(model.low_basis_states)==4
    out=mixed_transverse_partition(model,[80.,300.,1000.])
    assert out['full_occupation_state_count']==45
    assert out['low_state_count']+out['high_state_count']==45
    allstates=np.array(list(occupation_shells(2,8)))
    energy=model.hdc_model.energies(allstates)
    keep=np.array([tuple(s) not in set(map(tuple,model.low_basis_states)) for s in allstates])
    combined=np.r_[energy[keep],321.+model.low_excitations_cm]
    expected=logsumexp(-HC_OVER_KB_CM_K/np.array([80.,300.,1000.])[:,None]*combined,axis=1)
    np.testing.assert_allclose(out['log_partition'],expected,atol=1e-13)


def test_wang_landau_complement_matches_exact_without_subtraction():
    model=fixture_model();t=[30.,300.,1000.]
    exact=mixed_transverse_partition(model,t)
    sampled=mixed_transverse_partition(model,t,method='wang_landau',replicas=3,
        sampling_controls=dict(steps=150000,energy_bins=32,walkers=2,check_interval=500,minimum_visits_per_bin=10))
    np.testing.assert_allclose(sampled['log_partition'],exact['log_partition'],atol=.06)
    assert sampled['high_moments_exclude_low_states']
    assert not sampled['diagonalization_per_WL_move']


def test_domain_certificate_rejects_unphysical_high_quanta():
    high=HDCPolynomialEnergy(0.,[100.],[[-2.]])
    with pytest.raises(ValueError,match='certified maximum is 25'):
        MixedTransverseModel(high,np.array([[0]]),np.array([0.]),100)


def test_gaussian_regularized_mode_table_extends_usable_domain():
    # A physical mode table replaces the descending diagonal polynomial.
    high=HDCPolynomialEnergy(0.,[100.],[[-2.]])
    levels=np.arange(101,dtype=float)[None,:]*100.
    model=MixedTransverseModel(high,np.array([[0]]),np.array([0.]),100,levels)
    out=mixed_transverse_partition(model,[300.])
    assert out['full_occupation_state_count']==101
    assert out['high_model']=='regularized_mode_levels_HDC_cross'


def test_polyad_on_basis_edge_is_rejected():
    high=HDCPolynomialEnergy(0.,[100.],[[-.1]])
    result=SimpleNamespace(states=((0,),(1,),(2,)),energies_cm=np.array([0.,99.,199.]),blocks=({'indices':(1,2)},))
    with pytest.raises(ValueError,match='boundary'):
        mixed_from_gvpt2(high,result,low_max_total_quanta=1,max_total_quanta=6)
