import numpy as np
import pytest
from matrix_architect.partitioned_residual import ResidualJets,residual_covariance
from matrix_kinetics.capture_global_radial import (
    GlobalKernelFactor,GlobalRadialAngularResidual,radial_angular_jets,short_range_jets,grouped_training_folds)
from matrix_kinetics.capture_pes import FragmentAngularGramChart


def geometry():
    a=np.array([[-.7,0,0],[.7,0,0],[0,.5,0]])
    b=np.array([[0,0,-.4],[0,0,.4]])
    x=np.stack([np.concatenate((a,b+[.3,.4,r])) for r in np.linspace(3,6,12)])
    chart=FragmentAngularGramChart(((0,1,2),(3,4)))
    q,j=chart.jets(x)
    extent=sum(np.mean(np.sum((g-g.mean(0))**2,axis=1)) for g in (a,b))
    return x,q,j,extent


def test_transform_window_force_and_replay():
    x,q,j,extent=geometry();d=q.shape[1];dx=np.broadcast_to(np.eye(d),(len(q),d,d))
    z,dz=radial_angular_jets(q,dx,extent,6)
    jets=short_range_jets(z,dz,6.,1.)
    co=np.random.default_rng(42).normal(size=len(q)*(d+1))*1e-5
    f=GlobalRadialAngularResidual(jets,co,np.ones(d),tuple([tuple(range(d))]),extent,6,6.,1.)
    query=q[[3,6]].copy();e,g=f.predict(query)
    for k in range(d):
        h=1e-8 if k==0 else 1e-5;step=np.eye(d)[k]*h
        finite=(f.energy_values(query+step)-f.energy_values(query-step))/(2*h)
        np.testing.assert_allclose(finite,g[:,k],rtol=2e-6,atol=1e-8)
    replay=GlobalRadialAngularResidual.from_dict(f.to_dict())
    np.testing.assert_array_equal(replay.predict(query)[0],e)
    far=q[:1].copy();far[:,0]=(10**2+extent)**-2
    np.testing.assert_array_equal(f.predict(far)[0],0.)
    np.testing.assert_array_equal(f.predict(far)[1],0.)


def test_joint_positive_physical_and_kernel_solve():
    rng=np.random.default_rng(7);z=rng.uniform(-1,1,(18,2));dz=np.broadcast_to(np.eye(2),(18,2,2))
    jets=ResidualJets(z,dz,np.ones((18,1)),np.zeros((18,2,1)))
    length=np.array([.7,.5]);perms=((0,1),)
    k=residual_covariance(jets,jets,length=length,permutations=perms)
    a=rng.normal(size=(18,3,4));p=np.array([.003,.002,.001,.004])
    y=a@p+(k@rng.normal(size=54)*1e-4).reshape(18,3)
    factor=GlobalKernelFactor(jets,lengths=length,permutations=perms,ridge=1e-8)
    physical,coeff,report=factor.fit(a,y,source_roles=['qm_training']*18)
    assert report['numerically_converged'] and report['training_pass']
    assert np.all(physical>=0)
    assert abs(a@physical+(k@coeff).reshape(18,3)-y).max()<1e-4
    with pytest.raises(ValueError,match='construction'):
        factor.fit(a,y,source_roles=['qm_validation']*18)


def test_grouped_cv_preserves_orbits_and_rays():
    z=np.column_stack((np.arange(12),np.arange(12)*.1));z[1]=z[0]
    folds,groups=grouped_training_folds(z,((0,1),),list(map(str,range(12))),[(2,3,4)],5)
    assert folds[0]==folds[1] and folds[2]==folds[3]==folds[4]
    assert set(folds)==set(range(5))
    assert any(set(g)=={2,3,4} for g in groups)
