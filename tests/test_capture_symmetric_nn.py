"""Independent product/coordinate-rule and symmetry checks for the native NN."""
import numpy as np
from matrix_kinetics.capture_nn import EnergyGradientNetwork,SymmetricEnvelopedNetwork


def test_symmetrized_enveloped_nn_derivatives_and_roundtrip():
    rng=np.random.default_rng(42)
    net=EnergyGradientNetwork(((rng.normal(size=(5,3)),rng.normal(size=5)),
         (rng.normal(size=(1,5)),np.zeros(1))),np.array([.3,.1,-.2]),np.array([.2,.7,.5]),.005,dict(test=True))
    model=SymmetricEnvelopedNetwork(net,np.array([.01,1.,1.]),((0,1,2),(0,2,1)),.2)
    q=np.array([[.008,.2,-.1],[.003,-.4,.7]])
    e,g=model.predict(q)
    for i in range(3):
        h=1e-7 if i==0 else 1e-5;step=np.eye(3)[i]*h
        fd=(model.energy_values(q+step)-model.energy_values(q-step))/(2*h)
        np.testing.assert_allclose(fd,g[:,i],atol=2e-10,rtol=3e-7)
    ee,gg=model.predict(q[:,[0,2,1]])
    np.testing.assert_allclose(ee,e,atol=1e-16)
    np.testing.assert_allclose(gg,g[:,[0,2,1]],atol=1e-15)
    dx=rng.normal(size=(2,2,3))
    np.testing.assert_allclose(model.predict(q,dx)[1],np.einsum('np,nkp->nk',g,dx),atol=1e-15)
    replay=SymmetricEnvelopedNetwork.from_dict(model.to_dict())
    np.testing.assert_array_equal(replay.predict(q)[0],e)
    np.testing.assert_array_equal(replay.predict(q)[1],g)


def test_lbfgs_continues_fixed_network_and_same_enveloped_force_loss():
    x=np.linspace(-.8,.8,11)[:,None];dx=np.ones((len(x),1,1))
    net=EnergyGradientNetwork(((np.array([[.2],[.5],[-.4],[.8]]),np.array([.1,-.2,.3,-.1])),
        (np.zeros((1,4)),np.zeros(1))),np.zeros(1),np.ones(1),.005,
        dict(source_kinds=['qm_training']*len(x),source_ids=[str(i) for i in range(len(x))]))
    before=net.potential_id
    amp=np.exp(-.2*x[:,0]**2);damp=(-.4*x[:,0]*amp)[:,None]
    energy=amp*.003*x[:,0];gradient=amp[:,None]*.003+damp*.003*x
    refined=net.refine_lbfgs(x,energy,gradient,dx,amplitudes=amp,
        amplitude_derivatives=damp,max_iter=100)
    assert net.potential_id==before
    assert refined.provenance['lbfgs']['initial_network_id']==before
    assert refined.provenance['lbfgs']['iterations']<=100
    e,g=refined.predict(x,dx,amplitudes=amp,amplitude_derivatives=damp)
    assert abs(e-energy).max()<1e-4
    assert abs(g-gradient).max()<1e-4


def test_distance_and_gram_envelopes_are_the_same_cartesian_function():
    def constant(d):
        return EnergyGradientNetwork(((np.zeros((1,d)),np.ones(1)),),np.zeros(d),np.ones(d),1.,dict(test=True))
    distance=np.array([[2.2,4.3],[3.1,3.8]])
    mean_square=(distance**2).mean(1);gram=mean_square[:,None]**-2
    a=SymmetricEnvelopedNetwork(constant(1),np.ones(1),((0,),),.2)
    b=SymmetricEnvelopedNetwork(constant(2),np.ones(2),((0,1),),.2,
        envelope_scale_angstrom=3*np.sqrt(2),envelope_feature_power=1,envelope_indices=(0,1))
    ea,ga=a.predict(gram);eb,gb=b.predict(distance)
    dq=-2*distance*mean_square[:,None]**-3
    np.testing.assert_allclose(ea,eb,atol=1e-15)
    np.testing.assert_allclose(ga*dq,gb,atol=1e-15)
    assert 'envelope_indices' not in a.to_dict()
    assert b.to_dict()['schema'].endswith('.v2')
    replay=SymmetricEnvelopedNetwork.from_dict(b.to_dict())
    np.testing.assert_array_equal(replay.predict(distance)[0],eb)
    np.testing.assert_array_equal(replay.predict(distance)[1],gb)
