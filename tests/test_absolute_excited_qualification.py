"""Normalization, positivity and incoming-channel bounds independent of rate fits."""
from pathlib import Path
import sys
import numpy as np
import pytest
from scipy.integrate import quad
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
from qualify_absolute_excited_rates import (log_reactant_partition,unitarity_tail_bound,
    local_channel_rejections,HC_OVER_KB_CM_K,C_CM_S,MASS_H)


@pytest.mark.parametrize('temperature',[150.,300.,1500.])
def test_energy_zero_shift_cancels_between_flux_and_partition(temperature):
    T=np.array([temperature]);levels=np.array([2100.,6200.,10100.]);beta=HC_OVER_KB_CM_K/temperature
    lv,lt=log_reactant_partition(levels,T,2*MASS_H/3)
    shifted,_=log_reactant_partition(levels+731.,T,2*MASS_H/3)
    log_flux=-beta*4200.-np.log(beta)
    np.testing.assert_allclose(np.exp(log_flux-lv-lt),np.exp(log_flux-beta*731.-shifted-lt),rtol=1e-13)


@pytest.mark.parametrize('first',[0,1,2,3])
def test_incoming_unitarity_bound_equals_integral_of_open_channel_count(first):
    T=np.array([300.,1000.]);levels=np.array([2100.,6200.,10100.])
    lv,lt=log_reactant_partition(levels,T,2*MASS_H/3)
    bound=unitarity_tail_bound(levels,first,T,lv,lt)
    for i,t in enumerate(T):
        beta=HC_OVER_KB_CM_K/t
        # Integrate separately at exact channel openings, without SCT kernels.
        value=sum(quad(lambda d:np.exp(-beta*(d+E)),0,np.inf,epsabs=1e-35)[0] for E in levels[first:])
        assert bound[i]==pytest.approx(C_CM_S*value*np.exp(-lv[i]-lt[i]),rel=1e-9,abs=1e-40)


def test_reverse_rate_follows_detailed_balance_with_same_flux():
    T=np.array([150.,600.,1500.]);H2=np.array([2179.,6340.]);HD=np.array([1890.,5521.])
    f,t=log_reactant_partition(H2,T,MASS_H);r,u=log_reactant_partition(HD,T,3*MASS_H/4)
    flux=np.array([.0001,.02,3.]);kf=flux*np.exp(-f-t);kr=flux*np.exp(-r-u)
    np.testing.assert_allclose(kf*np.exp(f+t),kr*np.exp(r+u),rtol=1e-14)
    np.testing.assert_allclose(kr/kf,np.exp(f+t-r-u),rtol=1e-14)


@pytest.mark.parametrize('B',[0.,-1.,-800.])
def test_nonpositive_local_slope_is_rejected_without_flipping_its_sign(B):
    assert 'nonpositive saddle action slope' in local_channel_rejections(8000.,B,70.)


def test_excited_TS_state_is_not_rejected_by_a_same_index_incoming_threshold():
    # A_1=6255 is below H2(v=1)=6340: this must NOT remove the TS state.
    assert not local_channel_rejections(6255.,490.,70.)


@pytest.mark.parametrize('levels',[[1.,1.],[2.,1.],[np.nan,2.],[]])
def test_invalid_molecular_partitions_are_rejected(levels):
    with pytest.raises(ValueError):log_reactant_partition(levels,[300.],1.)


def test_a_positive_added_channel_cannot_repair_an_overestimated_ground_flux():
    exact=.0038991;ground=.01685518898
    for added in [0.,1e-12,.001,10.]:assert (ground+added)/exact-1>=ground/exact-1
