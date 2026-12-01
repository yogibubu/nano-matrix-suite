import numpy as np
from matrix_kinetics.periodic_leads import periodic_lead_channels
from matrix_kinetics.coupled_channels import _lead,coupled_block_transmission


def test_periodic_self_energy_matches_scalar_lead_in_any_channel_basis():
    q=np.array([[.8,-.6],[.6,.8]])
    threshold=q.T@np.diag([0.,.8])@q;t=2.
    energy=np.array([.1,.7,1.7,3.2])
    _,_,expected,_=_lead(threshold,energy,t)
    _,_,actual,_=periodic_lead_channels(threshold+2*t*np.eye(2),-t*np.eye(2),energy)
    np.testing.assert_allclose(actual,expected,atol=1e-11)


def test_uniform_noncommuting_periodic_chain_transmits_all_open_channels():
    d=np.array([[2.4,.4],[.4,3.2]])
    b=np.array([[-1.1,.15],[.15,-.7]])
    energy=np.array([1.13,2.13,3.13])
    onsite=np.broadcast_to(d,(13,2,2));hopping=np.broadcast_to(b,(12,2,2))
    actual=coupled_block_transmission(onsite,hopping,energy,
        left_threshold_matrix_cm=None,right_threshold_matrix_cm=None,
        left_lead_hopping_cm=None,right_lead_hopping_cm=None,
        left_periodic_lead=dict(onsite_cm=d,outgoing_hopping_cm=b.T),
        right_periodic_lead=dict(onsite_cm=d,outgoing_hopping_cm=b))
    _,widths,_,_=periodic_lead_channels(d,b,energy)
    expected=(widths>0).sum(axis=1)
    np.testing.assert_allclose(actual['cumulative_reaction_probability'],expected,atol=1e-9)
    assert actual['maximum_flux_error']<1e-9
