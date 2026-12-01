import numpy as np
import pytest
from matrix_kinetics.coupled_channels import coupled_channel_transmission
from matrix_kinetics.quartic_path_core import discrete_1d_transmission


def test_scalar_matches_resident_resolvent():
    x=np.linspace(-5.,5.,501);v=700./np.cosh(x)**2;energy=np.array([100.,300.,699.,900.])
    actual=coupled_channel_transmission(x,v[:,None,None],energy)
    expected=discrete_1d_transmission(x,v,energy,check_flux=True)
    np.testing.assert_allclose(actual['log_incoming_transmission'][:,0],expected['log_transmission'],atol=2e-8)
    assert actual['maximum_flux_error']<1e-8


def test_factorized_channels_and_closed_thresholds():
    x=np.linspace(-5.,5.,301);v=500./np.cosh(x)**2;energy=np.array([100.,500.,1000.,2000.])
    levels=np.array([0.,400.,1300.]);mat=v[:,None,None]*np.eye(3)+np.diag(levels)
    actual=coupled_channel_transmission(x,mat,energy)
    expected=np.array([np.exp(discrete_1d_transmission(x,v+w,energy)['log_transmission']) for w in levels]).T
    np.testing.assert_allclose(actual['incoming_transmission'],expected,atol=2e-8)
    np.testing.assert_allclose(actual['cumulative_reaction_probability'],expected.sum(axis=1),atol=2e-8)
    assert actual['closed_virtual_channels_retained']
    assert not actual['reactive_action_inversion']


def test_genuine_coupling_unitarity_and_constant_basis_rotation():
    x=np.linspace(-6.,6.,401);a=1/np.cosh(x)**2
    v=a[:,None,None]*np.array([[700.,320.],[320.,100.]])+np.diag([0.,900.])
    energy=np.array([50.,400.,800.,1000.,1400.]);q=np.array([[.8,-.6],[.6,.8]])
    actual=coupled_channel_transmission(x,v,energy)
    rotated=coupled_channel_transmission(x,q.T@v@q,energy)
    np.testing.assert_allclose(actual['cumulative_reaction_probability'],rotated['cumulative_reaction_probability'],atol=2e-8)
    assert actual['maximum_flux_error']<1e-8
    assert rotated['maximum_flux_error']<1e-8


def test_against_direct_dense_green_matrix():
    from matrix_kinetics.coupled_channels import _lead
    x=np.linspace(-3.,3.,21);energy=np.array([1.2,2.1]);t=.5/(x[1]-x[0])**2
    v=np.diag([0.,.8])[None]+np.exp(-x*x)[:,None,None]*np.array([[1.5,.6],[.6,.3]])
    actual=coupled_channel_transmission(x,v,energy,kinetic_coefficient_cm=.5)
    _,_,sl,_=_lead(v[0],energy,t);_,_,sr,_=_lead(v[-1],energy,t)
    exact=[]
    for i,e in enumerate(energy):
        h=np.kron(np.eye(len(x)),2*t*np.eye(2))
        for j in range(len(x)):h[2*j:2*j+2,2*j:2*j+2]+=v[j]
        h+=np.kron(np.diag(np.full(len(x)-1,-t),1)+np.diag(np.full(len(x)-1,-t),-1),np.eye(2))
        m=e*np.eye(len(h),dtype=complex)-h;m[:2,:2]-=sl[i];m[-2:,-2:]-=sr[i]
        green=np.linalg.inv(m)[-2:,:2]
        gl=1j*(sl[i]-sl[i].conj().T);gr=1j*(sr[i]-sr[i].conj().T)
        exact.append(np.trace(gr@green@gl@green.conj().T).real)
    np.testing.assert_allclose(actual['cumulative_reaction_probability'],exact,atol=1e-11)


def test_invalid_operators_rejected():
    x=np.linspace(-2.,2.,20);v=np.zeros((20,2,2));v[:,0,1]=1
    with pytest.raises(ValueError,match='Hermitian'):
        coupled_channel_transmission(x,v,[1.])


def test_closed_virtual_channel_changes_open_transmission():
    x=np.linspace(-5.,5.,301);a=1/np.cosh(x)**2
    v=a[:,None,None]*np.array([[700.,320.],[320.,100.]])+np.diag([0.,900.])
    energy=np.array([300.,600.])
    full=coupled_channel_transmission(x,v,energy)
    cut=coupled_channel_transmission(x,v[:,:1,:1],energy)
    assert np.all(full['incoming_transmission'][:,1]==0.)
    assert np.max(abs(full['cumulative_reaction_probability']-cut['cumulative_reaction_probability']))>1e-4
    assert full['maximum_flux_error']<1e-8


def test_invariance_under_independent_basis_rotation_at_every_site():
    from matrix_kinetics.coupled_channels import coupled_block_transmission
    x=np.linspace(-4.,4.,101);t=.5/(x[1]-x[0])**2;a=1/np.cosh(x)**2
    v=np.diag([0.,.8])[None]+a[:,None,None]*np.array([[1.5,.6],[.6,.3]])
    energy=np.array([.3,.7,1.2,2.1]);h=v+2*t*np.eye(2)
    theta=.7*np.sin(2*x)+.3*x
    u=np.array([[[np.cos(q),-np.sin(q)],[np.sin(q),np.cos(q)]] for q in theta])
    onsite=u.swapaxes(1,2)@h@u
    hopping=-t*(u[:-1].swapaxes(1,2)@u[1:])
    actual=coupled_block_transmission(onsite,hopping,energy,
        left_threshold_matrix_cm=u[0].T@v[0]@u[0],right_threshold_matrix_cm=u[-1].T@v[-1]@u[-1],
        left_lead_hopping_cm=t,right_lead_hopping_cm=t)
    expected=coupled_channel_transmission(x,v,energy,kinetic_coefficient_cm=.5)
    np.testing.assert_allclose(actual['cumulative_reaction_probability'],expected['cumulative_reaction_probability'],atol=1e-10)
    assert actual['maximum_flux_error']<1e-9


def test_energy_batching_keeps_every_energy_and_channel():
    x=np.linspace(-4.,4.,81);a=1/np.cosh(x)**2
    v=np.diag([0.,900.])[None]+a[:,None,None]*np.array([[700.,100.],[100.,100.]])
    energy=np.linspace(100.,1600.,31)
    full=coupled_channel_transmission(x,v,energy)
    batched=coupled_channel_transmission(x,v,energy,maximum_batch_bytes=8192)
    assert batched['energy_batches']>1
    np.testing.assert_array_equal(batched['energies_cm'],energy)
    np.testing.assert_allclose(batched['incoming_transmission'],full['incoming_transmission'],atol=1e-11)
    assert batched['maximum_flux_error']<1e-8
