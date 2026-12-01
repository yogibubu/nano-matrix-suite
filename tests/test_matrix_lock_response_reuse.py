"""Point-local response reuse and observation-only Hellmann--Feynman actions."""
from dataclasses import replace
import numpy as np
import pytest
from matrix_rovib import LAMRotationSurface
from matrix_rovib.lam_global_fit import _backend
from matrix_rovib.lam_surface_response import native_surface_response, prepare_surface_response_workspace


def problem(d=1):
    q=tuple(np.arange(17 if d==1 else 9)*2*np.pi/(17 if d==1 else 9) for _ in range(d))
    mesh=np.meshgrid(*q,indexing='ij');shape=tuple(map(len,q))
    potential=sum((30+13*k)*(1-np.cos(x))+(2+k)*np.sin(2*x) for k,x in enumerate(mesh))
    f=np.broadcast_to(np.diag([80+21*k for k in range(d)]),shape+(d,d)).copy()
    f=f*(1+.05*np.cos(mesh[0]))[...,None,None]
    rho=np.zeros(shape+(3,d));rho[...,0,0]=.13+.02*np.sin(mesh[0])
    r=np.broadcast_to(np.diag([1000.,700.,500.]),shape+(3,3)).copy()
    s=LAMRotationSurface(coordinates=q,potential_MHz=potential,F_MHz=f,rho=rho,R_MHz=r,periodic=(True,)*d)
    request=dict(schema='matrix.lock.lam_spectral_fit.v1',lam_states=7,
        variables=[dict(path=path,initial=1.,scale=1.) for path in ('potential.scale','F.scale','rho.scale')],
        observations=[dict(lower=dict(J=0,reference_index=0),upper=dict(J=J,reference_index=k),
            frequency_MHz=0.,uncertainty_MHz=1.) for J in (1,2,3) for k in (0,2)],
        options=dict(jacobian_scheme='analytic',lam_contraction='fixed',basis_response_states=0))
    return s,request


@pytest.mark.parametrize('d',[1,2])
def test_shared_response_matches_fresh_workspace(d):
    s,request=problem(d);context=_backend(s,request)
    _,fitted,solved,_=context['predict'](context['x0'])
    direction=dict(potential_MHz=.3*s.potential_MHz,F_MHz=.2*s.F_MHz)
    workspace=prepare_surface_response_workspace(fitted,solved)
    old,du=native_surface_response(fitted,solved,direction,response_states=0)
    new,dv=native_surface_response(fitted,solved,direction,response_states=0,workspace=workspace)
    for J in old:
        assert len(old[J])==len(new[J])
        for (a,b),(c,d) in zip(old[J],new[J],strict=True):
            np.testing.assert_allclose(a,c,atol=1e-12)
            np.testing.assert_allclose(b,d,atol=1e-12)
    np.testing.assert_array_equal(du,dv)
    assert not workspace['base_action'].flags.writeable
    with pytest.raises(ValueError,match='different coefficients'):
        native_surface_response(replace(fitted,potential_MHz=fitted.potential_MHz+1),solved,
            direction,response_states=0,workspace=workspace)


@pytest.mark.parametrize('d',[1,2])
def test_derivatives_match_finite_differences_and_prepare_shared_actions_once(d,monkeypatch):
    import matrix_rovib.lam_surface_response as response
    original=response.prepare_surface_response_workspace;calls=[]
    def record(*a,**kw):
        calls.append(1);return original(*a,**kw)
    monkeypatch.setattr(response,'prepare_surface_response_workspace',record)
    s,request=problem(d);context=_backend(s,request);x=context['x0']
    actual=context['jac'](x)
    assert len(calls)==1
    expected=[]
    for k in range(len(x)):
        delta=np.zeros_like(x);delta[k]=1e-5
        expected.append((context['predict'](x+delta)[0]-context['predict'](x-delta)[0])/(2e-5))
    np.testing.assert_allclose(actual,np.array(expected).T,atol=3e-6,rtol=3e-5)
