from itertools import combinations
from math import comb
import numpy as np
from matrix_kinetics.additive_hermite import additive_covariance
from matrix_kinetics.capture_pes import _covariance,EnvelopedHermiteResidual


def test_additive_energy_force_covariance_equals_explicit_subset_sum():
    rng=np.random.default_rng(38)
    x,y=rng.normal(size=(4,4)),rng.normal(size=(3,4))
    dx,dy=rng.normal(size=(4,2,4)),rng.normal(size=(3,3,4))
    lengths=np.array([.7,.9,1.1,1.3])
    for order in (1,2,3,4):
        expected=np.zeros((12,12))
        for size in range(1,order+1):
            for subset in combinations(range(4),size):
                s=list(subset)
                expected+=_covariance(x[:,s],dx[:,:,s],y[:,s],dy[:,:,s],lengths[s])/comb(4,size)/order
        np.testing.assert_allclose(additive_covariance(x,dx,y,dy,lengths,order),expected,atol=2.e-15,rtol=2.e-13)


def test_additive_field_is_positive_semidefinite_symmetric_and_serializable():
    rng=np.random.default_rng(13);q=2+rng.random((5,4));dq=rng.normal(size=(5,2,4))
    model=EnvelopedHermiteResidual(q,dq,rng.normal(size=15),np.full(4,.8),0.,1.,
        reflection=(1.,)*4,envelope_indices=tuple(range(4)),
        symmetry_permutations=((0,1,2,3),(1,0,3,2)),interaction_order=2)
    covariance=model.covariance(q,dq)
    np.testing.assert_allclose(covariance,covariance.T,atol=1.e-16)
    assert np.linalg.eigvalsh(covariance).min()>-1.e-14
    replay=EnvelopedHermiteResidual.from_dict(model.to_dict())
    np.testing.assert_array_equal(replay.covariance(q,dq),covariance)
    e,g=model.predict(q);step=1.e-5
    for j in range(4):
        d=np.eye(4)[j]*step
        np.testing.assert_allclose((model.energy_values(q+d)-model.energy_values(q-d))/(2*step),g[:,j],atol=1.e-10)
