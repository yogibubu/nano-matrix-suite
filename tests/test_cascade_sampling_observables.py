"""Whole-column sampling diagnostics must retain spectral cancellations."""
import numpy as np
import pytest
from matrix_trinity.cascade_sampling import residual_observable_diagnostics


def test_exact_replicas_have_zero_sampling_error_and_scale_independently():
    rates=np.array([[1.,2.,3.,4.],[3.,1.,4.,2.]])
    leave=np.broadcast_to(rates,(8,)+rates.shape).copy()
    result=residual_observable_diagnostics(rates,rates,leave,[400.,1000.,1400.,3000.])
    assert result['qualified'] and not result['production_substitution']
    assert all(max(row)==0 for row in result['diagnostics'].values())
    for band in result['bands'].values():
        assert max(band['normalized_profile_two_se_L1'])<1e-14
    scales=np.array([1e-8,1e9])[:,None]
    other=residual_observable_diagnostics(rates*scales,rates*scales,leave*scales,[400.,1000.,1400.,3000.])
    assert other['qualified']


def test_constant_total_rate_cannot_hide_uncertain_midinfrared_shape():
    rates=np.array([[1.,1.],[2.,2.]])
    leave=np.broadcast_to(rates,(4,)+rates.shape).copy()
    leave[:,0,:]+=np.array([[.2,-.2],[-.2,.2],[.2,-.2],[-.2,.2]])
    result=residual_observable_diagnostics(rates,rates,leave,[1000.,1400.])
    assert max(result['diagnostics']['total_rate_two_se_relative'])==0
    assert not result['qualified']
    assert not result['bands']['midIR']['qualified']
    assert not any(result['bands']['CH']['active_models'])


def test_variance_and_negative_cross_mass_are_not_hidden_by_positive_rates():
    rates=np.ones((2,2));cross=np.array([[-.1,1.],[1.,1.]])
    result=residual_observable_diagnostics(rates,cross,np.broadcast_to(cross,(4,2,2)),[1000.,3000.])
    assert not result['qualified']
    assert result['diagnostics']['negative_cross_mass_relative'][0]>.01
    assert result['bands']['midIR']['unstable_models'][0]
    assert not residual_observable_diagnostics(np.zeros((2,2)),np.zeros((2,2)),np.zeros((4,2,2)),[1000.,3000.])['qualified']


def test_invalid_replicas_or_downward_gaps_are_rejected():
    rates=np.ones((2,2))
    with pytest.raises(ValueError):residual_observable_diagnostics(rates,rates,np.ones((2,2,2)),[1000.,3000.])
    with pytest.raises(ValueError):residual_observable_diagnostics(rates,rates,np.ones((4,2,2)),[0.,3000.])
