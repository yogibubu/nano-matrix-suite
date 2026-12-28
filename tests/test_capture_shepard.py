import numpy as np
import pytest
from matrix_dvr.euclidean_shepard import EuclideanShepardHermiteField
from matrix_dvr.periodic_shepard import inverse_distance_partition
from matrix_kinetics.capture_shepard import ShepardCaptureResidual


def example():
    rng=np.random.default_rng(42);n=13;d=2
    x=rng.uniform(-1,1,(n,d));u=np.broadcast_to(np.eye(d),(n,d,d))
    return EuclideanShepardHermiteField(x,np.sum(x*x,axis=1),2*x,u,
        np.broadcast_to(2*np.eye(d),(n,d,d)),np.ones(n),
        np.tile([1.,0.],(n,1)),np.arange(n),np.full(n,.001),np.zeros(n))


def test_cardinal_energy_gradient_and_free_curvatures():
    f=example();f.theta=np.arange(13)*123.
    e,g,a=f.predict(f.nodes,design=True)
    np.testing.assert_allclose(e,f.values,atol=1e-14)
    np.testing.assert_allclose(g,f.first,atol=1e-13)
    np.testing.assert_allclose(a,0.,atol=1e-14)


def test_gradient_design_and_serialization():
    f=example();x=np.array([[.15,-.21],[.7,.3]])
    _,g,a=f.predict(x,design=True);h=1e-6
    for k in range(2):
        step=np.eye(2)[k]*h
        np.testing.assert_allclose(g[:,k],(f.predict(x+step)[0]-f.predict(x-step)[0])/(2*h),rtol=1e-6,atol=1e-8)
    e0,g0=f.predict(x);f.theta=np.arange(13)/3
    e1,g1=f.predict(x)
    np.testing.assert_allclose(np.column_stack((e1-e0,g1-g0)),a@f.theta,atol=1e-14)
    replay=EuclideanShepardHermiteField.from_dict(f.to_dict())
    np.testing.assert_array_equal(replay.predict(x)[0],e1)


def test_partition_small_entries_and_hit_limit():
    w,dw=inverse_distance_partition(np.array([[0.,1.],[1e-8,1.]]),first=np.ones((2,2,1)))
    np.testing.assert_array_equal(w[0],[1.,0.]);assert w[1,1]>0
    np.testing.assert_allclose(w.sum(axis=1),1.);np.testing.assert_allclose(dw.sum(axis=1),0.,atol=1e-14)


def test_envelope_and_overlap_objective():
    f=example();f.nodes[:,0]=np.linspace(.01,.1,13)
    residual=ShepardCaptureResidual(f,np.ones(2),((0,1),),.1)
    x=np.array([[.05,.2],[.07,-.2]]);dx=np.broadcast_to(np.eye(2),(2,2,2))
    _,g,a=residual.predict(x,dx,True);h=1e-7
    for k in range(2):
        step=np.eye(2)[k]*h
        np.testing.assert_allclose(g[:,k],(residual.energy_values(x+step)-residual.energy_values(x-step))/(2*h),rtol=1e-6,atol=1e-8)
    hh,b=residual.overlap_objective(x,dx)
    np.testing.assert_allclose(hh,hh.T,atol=1e-13)
    assert np.linalg.eigvalsh(hh).min()>-1e-10
    f.theta=np.linspace(-.2,.3,13)
    e1,g1=residual.predict(x,dx);f.theta[:]=0;e0,g0=residual.predict(x,dx)
    np.testing.assert_allclose(np.column_stack((e1-e0,g1-g0)),a@np.linspace(-.2,.3,13),atol=1e-14)


def test_local_qr_fits_energy_and_gradient_without_controls():
    from matrix_kinetics.capture_shepard import fit_local_shepard
    rng=np.random.default_rng(7);x=rng.uniform(-1,1,(18,2))
    dx=np.broadcast_to(np.eye(2),(len(x),2,2))
    y=np.column_stack((np.sum(x*x,axis=1),2*x))
    op=np.zeros((len(x),3,3));op[:,0,0]=1.
    f,meta=fit_local_shepard(x,dx,y,op,np.ones(2),((0,1),),np.tile([1.,0.],(len(x),1)))
    e,g=f.predict(x)
    np.testing.assert_allclose(e,y[:,0],atol=1e-14)
    np.testing.assert_allclose(g,y[:,1:],atol=1e-13)
    assert meta['neighbors'].shape==(18,11)


def test_periodic_shared_partition_preserves_second_derivative():
    from matrix_dvr.periodic_shepard import PeriodicShepardHermiteField
    x=np.array([[-1.],[.2],[1.7]])
    f=PeriodicShepardHermiteField(x,np.cos(x),-np.sin(x)[:,:,None],-np.cos(x)[:,:,None,None],np.array([.8]))
    query=np.array([[.6],[2.2]]);h=1e-5
    np.testing.assert_allclose(f.evaluate(query,[1]),(f.evaluate(query+h)-f.evaluate(query-h))/(2*h),rtol=1e-7,atol=1e-8)
    np.testing.assert_allclose(f.evaluate(query,[2]),(f.evaluate(query+h,[1])-f.evaluate(query-h,[1]))/(2*h),rtol=1e-7,atol=1e-8)


def test_overlap_objective_rejects_nonbaseline_state():
    f=example();f.theta[0]=1.
    r=ShepardCaptureResidual(f,np.ones(2),((0,1),),.1)
    with pytest.raises(ValueError,match='zero-curvature baseline'):
        r.overlap_objective(np.array([[.1,.2]]),np.ones((1,1,2)))


def test_local_qr_minimizes_the_evaluated_enveloped_damped_jet():
    from matrix_kinetics.capture_shepard import fit_local_shepard
    rng=np.random.default_rng(12);x=rng.uniform(-1,1,(18,2))
    dx=np.broadcast_to(np.eye(2),(len(x),2,2))
    y=np.column_stack((np.sum(x*x,axis=1),2*x))
    amp=np.exp(-2*x[:,0]);op=np.zeros((len(x),3,3))
    op[:,0,0]=amp;op[:,1,0]=-2*amp
    f,meta=fit_local_shepard(x,dx,y,op,np.ones(2),((0,1),),np.tile([1.,0.],(len(x),1)))
    # Independently differentiate the actual evaluator with respect to the
    # stored Hessian, rather than duplicating the assembly formula.
    for i in (0,7,17):
        nn=meta['neighbors'][i];h=f.second[i].copy()
        def physical_local():
            _,_,e,g,_,_=f.local_jets(x[nn],dx[nn])
            v=e[:,i];gg=g[:,i]
            return np.column_stack((amp[nn]*v,op[nn,1:,0]*v[:,None]+amp[nn,None]*gg)).ravel()/1e-4
        prediction=physical_local();columns=[];co=[]
        for a,b in ((0,0),(0,1),(1,1)):
            step=np.zeros((2,2));step[a,b]=step[b,a]=1e-4
            f.second[i]=h+step;plus=physical_local()
            f.second[i]=h-step;minus=physical_local()
            columns.append((plus-minus)/2e-4);co.append(h[a,b])
        f.second[i]=h
        design=np.array(columns).T;scale=np.linalg.norm(design,axis=0)
        residual=prediction-y[nn].ravel()/1e-4
        stationarity=(design/scale).T@residual+1e-10*scale*np.array(co)
        np.testing.assert_allclose(stationarity,0.,atol=2e-6)
