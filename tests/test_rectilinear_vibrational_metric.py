"""Verify J=0 G'' against finite differences of a full inverse mass metric."""
import numpy as np
from matrix_trinity.rectilinear_rovibrational import rectilinear_vibrational_metric_second


def test_mixed_vibrational_metric_matches_full_inverse_covariant_metric():
    n=2;rng=np.random.default_rng(2371)
    reference=np.diag([.5,.4,2.,3.,4.])
    first=np.zeros((n,5,5))
    for i in range(n):
        mixed=rng.normal(size=(n,3))*.1
        first[i,:n,n:]=mixed;first[i,n:,:n]=mixed.T
    inv=np.linalg.inv(reference)
    g1=np.array([-inv@d@inv for d in first]).transpose(1,2,0)
    actual=rectilinear_vibrational_metric_second(inv,g1)
    def metric(q):return np.linalg.inv(reference+np.einsum('i,iab->ab',q,first))[:n,:n]
    h=1e-4
    for k in range(n):
        for l in range(n):
            ek=np.eye(n)[k]*h;el=np.eye(n)[l]*h
            expected=(metric(ek+el)-metric(ek-el)-metric(-ek+el)+metric(-ek-el))/(4*h*h)
            np.testing.assert_allclose(actual[:,:,k,l],expected,atol=3e-8,rtol=2e-6)
