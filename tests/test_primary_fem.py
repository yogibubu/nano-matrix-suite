import numpy as np
from matrix_dvr.primary_fem import primary_fem_blocks


def test_separable_metric_matches_standard_operator_and_exact_lead_hopping():
    s=np.linspace(-2,2,21);u=np.linspace(-3,3,31);v=np.zeros((len(s),len(u)-2));pref=2.
    metric=lambda a,b:np.broadcast_to(np.diag([3.,5.]),np.broadcast_arrays(a,b)[0].shape+(2,2))
    result=primary_fem_blocks(s,u,v,metric,kinetic_prefactor_cm=pref)
    ts=pref/(3*(s[1]-s[0])**2);tu=pref/(5*(u[1]-u[0])**2)
    eye=np.eye(len(u)-2);ons=(2*ts+2*tu)*eye-tu*(np.eye(len(u)-2,k=1)+np.eye(len(u)-2,k=-1))
    np.testing.assert_allclose(result['onsite_cm'],np.broadcast_to(ons,result['onsite_cm'].shape),atol=1e-12)
    np.testing.assert_allclose(result['hopping_cm'],np.broadcast_to(-ts*eye,result['hopping_cm'].shape),atol=1e-12)


def test_mixed_metric_has_positive_kinetic_energy():
    s=np.linspace(-2,2,11);u=np.linspace(-3,3,13);v=np.zeros((len(s),len(u)-2))
    metric=lambda a,b:np.broadcast_to(np.array([[2.,.7],[.7,1.]]),np.broadcast_arrays(a,b)[0].shape+(2,2))
    result=primary_fem_blocks(s,u,v,metric,kinetic_prefactor_cm=1.)
    d=result['onsite_cm'];b=result['hopping_cm'];size=len(s)*(len(u)-2);H=np.zeros((size,size))
    n=len(u)-2
    for i in range(len(s)):
        H[i*n:(i+1)*n,i*n:(i+1)*n]=d[i]
        if i<len(b):
            H[i*n:(i+1)*n,(i+1)*n:(i+2)*n]=b[i]
            H[(i+1)*n:(i+2)*n,i*n:(i+1)*n]=b[i].T
    assert np.linalg.eigvalsh(H)[0]>0
