"""Regular bending geometry, full-metric covariance and coupled quantization."""
import itertools
import numpy as np
import pytest
from matrix_dvr.stereographic_bend import FourAtomBendingChart
from matrix_dvr.full_metric import cartesian_internal_rotation_metric
from matrix_dvr.eckart_jet import local_eckart_rotation_torch,audit_coordinate_jet


MASS=np.array([15.,1.,2.,3.])


def test_round_trip_and_straight_chain_are_regular():
    chart=FourAtomBendingChart((2,0,3,1))
    for components in ((.2,.1),(0.,0.),(-.3,.2)):
        q=np.array([1.1,1.2,1.4,.8,*components]);x=chart.geometry(q)
        np.testing.assert_allclose(chart.values(x),q,atol=1e-14)
        jet=chart.jet(q)
        metric=cartesian_internal_rotation_metric(x,MASS,jet['tangents'],jet['second_derivatives'])
        assert np.linalg.eigvalsh(metric['covariant_metric']).min()>0
        assert np.all(np.isfinite(metric['log_volume_gradient']))
    with pytest.raises(ValueError):FourAtomBendingChart((0,0,1,2))
    with pytest.raises(ValueError):chart.geometry([1.,0.,1.,1.,0.,0.])


@pytest.mark.parametrize('components',[(.2,0.),(0.,0.)])
def test_coordinate_jet_and_full_kinetic_gauge_covariance(components):
    import torch
    from matrix_architect.distance_angular_response import squared_pair_distance_jet
    chart=FourAtomBendingChart((0,2,3,1));q=np.array([1.1,1.2,1.4,.8,*components])
    E=np.array([[.03,.01],[-.05,.02],[.02,.01],[.01,-.03],[1.,0.],[0.,1.]])
    native=chart.jet(q,transform=E);x=native['coordinates_angstrom']
    mt=torch.tensor(MASS,dtype=torch.float64);qt=torch.tensor(q,dtype=torch.float64);et=torch.tensor(E,dtype=torch.float64)
    rt=torch.tensor(x-np.average(x,axis=0,weights=MASS),dtype=torch.float64)
    def eckart(delta):
        moving=chart.geometry_torch(qt+et@delta);moving-=torch.sum(mt[:,None]*moving,dim=0)/mt.sum()
        return moving@local_eckart_rotation_torch(moving,rt,mt)
    zero=torch.zeros(2,dtype=torch.float64)
    j=torch.func.jacfwd(eckart)(zero).numpy();k=torch.func.jacfwd(torch.func.jacfwd(eckart))(zero).numpy()
    def independent(delta):
        y=chart.geometry(q+E@delta);y-=np.average(y,axis=0,weights=MASS)
        reference=x-np.average(x,axis=0,weights=MASS)
        U,s,Vh=np.linalg.svd((y*MASS[:,None]).T@reference)
        return (y@U@np.diag([1.,1.,np.linalg.det(U@Vh)])@Vh).ravel()
    audit=audit_coordinate_jet(independent,j.reshape(12,2),k.reshape(12,2,2),step=5e-5,
        first_tolerance=2e-6,second_tolerance=2e-4)
    assert audit['passed'],audit
    a=cartesian_internal_rotation_metric(x,MASS,native['tangents'],native['second_derivatives'])
    b=cartesian_internal_rotation_metric(x,MASS,j,k)
    np.testing.assert_allclose(a['kinetic_cm'][:2,:2],b['kinetic_cm'][:2,:2],atol=1e-10)
    np.testing.assert_allclose(a['log_volume_gradient'],b['log_volume_gradient'],atol=1e-11)
    assert abs(np.linalg.det(a['covariant_metric'])/np.linalg.det(b['covariant_metric'])-1)<1e-12
    # Nonstationary invariant scalar: retain the complete force/second-map term.
    pairs=list(itertools.combinations(range(4),2));v,J,D=squared_pair_distance_jet(x,pairs)
    f=np.arange(1,7)*.1+v*.2;g=J.T@f;H=.2*J.T@J+np.einsum('i,ijk->jk',f,D)
    def pull(first,second):
        T=first.reshape(12,2)
        return T.T@H@T+np.einsum('i,ijk->jk',g,second.reshape(12,2,2))
    np.testing.assert_allclose(pull(native['tangents'],native['second_derivatives']),pull(j,k),atol=1e-10)


def test_existing_curvilinear_dvr_keeps_both_mixed_terms():
    from matrix_dvr.curvilinear_sine import CurvilinearSineDVR
    G=np.array([[1.1,.1],[.1,.8]]);K=np.array([[1.3,.2],[.2,.7]])
    op=CurvilinearSineDVR([[-7.,7.],[-7.,7.]],[21,21],[60,60],
        lambda q:np.broadcast_to(G,(len(q),2,2)),lambda q:np.zeros_like(q),
        lambda q:.5*np.einsum('pi,ij,pj->p',q,K,q))
    result=op.solve(levels=6,tolerance=1e-10)
    frequencies=np.sqrt(np.linalg.eigvals(G@K).real)
    exact=sorted((a+.5)*frequencies[0]+(b+.5)*frequencies[1] for a in range(6) for b in range(6))[:6]
    np.testing.assert_allclose(result['energies_cm'],exact,atol=.001)
    assert result['residuals_cm'].max()<1e-7


def test_chart_selection_uses_the_reactive_graph_and_rejects_ambiguity():
    from types import SimpleNamespace
    def primitive(atoms,family):return SimpleNamespace(atoms=atoms,family=family,function='R')
    definition=SimpleNamespace(reference_coordinates_angstrom=np.zeros((4,3)),primitives=[
        primitive((3,1),'TS_REACTION_DISTANCE'),primitive((1,4),'TS_REACTION_DISTANCE'),primitive((3,2),'STRETCH')])
    assert FourAtomBendingChart.from_smith_definition(definition).order==(2,0,3,1)
    definition.primitives.append(primitive((4,2),'STRETCH'))
    with pytest.raises(ValueError,match='one terminal bend'):
        FourAtomBendingChart.from_smith_definition(definition)
