"""Algebraic HW vs the independent retained-contact oscillator control."""
from itertools import product
import numpy as np
import pytest
from matrix_rovib import algebraic_hw_dipole_orders, rectilinear_watson_operators
from matrix_trinity.normal_rovib import (
    rectilinear_watson_operators as control_operators, contract_normal_operators,
)
from matrix_rovib.native_rotor import angular_momentum_operators


def model(w, build=rectilinear_watson_operators):
    n=len(w)
    z=np.zeros((3,n,n))
    if n==2:
        z[:,0,1]=[.1,-.15,.2];z[:,1,0]=-z[:,0,1]
    return build(w,np.full((n,)*3,2.),np.full((n,)*4,.3),
        (np.diag([1.2,.9,.7]),np.full((3,3,n),.01),np.full((3,3,n,n),.002)),z,
        (np.array([.7,.2,-.1]),np.full((3,n),.2),np.full((3,n,n),.03),np.full((3,n,n,n),.01)),
        coordinate_id='same endpoint frame',provenance='finite algebraic test fixture')


@pytest.mark.parametrize('w',[(700.,),(400.,730.),(400.,800.),(500.,500.)])
def test_all_hw_words_and_independent_dense_contact(w):
    o=model(w);n=len(w);lo=(0,)*n;up=(1,)+(0,)*(n-1)
    a=algebraic_hw_dipole_orders(o,lo,up)
    reference = algebraic_hw_dipole_orders(o, lo, up, method='algebraic_control')
    np.testing.assert_allclose(reference.coefficients_debye, a.coefficients_debye,
                               atol=1e-14, rtol=1e-12)
    states=[x for x in product(range(8),repeat=n) if sum(x)<=7]
    L,U=states.index(lo),states.index(up);count=len(states)
    energies=np.array(states)@w;gap=energies[:,None]-energies[None,:]
    f=np.zeros_like(gap);np.divide(1,gap,out=f,where=abs(gap)>.01)
    o=model(w, control_operators)
    ps=(o.h30,*o.c21,*o.rotational_orders[1],o.h40,*o.c31_bare,*o.rotational_orders[2])
    raw=contract_normal_operators(ps,states)
    ds=contract_normal_operators(tuple(p for r in o.dipole_orders for p in r),states).reshape(3,3,count,count)
    # Distinct endpoint dimensions test the left/right direction-cosine order.
    jl=np.array(angular_momentum_operators(0));ju=np.array(angular_momentum_operators(1))
    phi=np.array([[[.1,.2,.3]],[[.3,-.2,.1]],[[.2j,.1,-.1j]]])
    ss=[]
    for angular in (jl,ju):
        nr=angular.shape[1];aw=[np.eye(nr),*angular,*(angular[i]@angular[j] for i in range(3) for j in range(3))]
        v=[sum(np.kron(raw[13*r+i],aw[i]) for i in range(13)) for r in range(2)]
        ff=np.kron(f,np.ones((nr,nr)));weight=v[0]*np.kron(1-(abs(gap)>.01)/2,np.ones((nr,nr)))
        s1=-ff*v[0];s2=-ff*(v[1]+weight@s1-s1@weight)
        ss.append((s1,s2))
    sl,tl=ss[0];su,tu=ss[1]
    d=[sum(np.kron(ds[q,i],phi[i]) for i in range(3)) for q in range(3)]
    expected=[d[0],d[1]+d[0]@su-sl@d[0],d[2]+d[1]@su-sl@d[1]+d[0]@tu-tl@d[0]+.5*d[0]@su@su+.5*sl@sl@d[0]-sl@d[0]@su]
    ref=np.array([x[L:L+1,3*U:3*(U+1)] for x in expected])
    np.testing.assert_allclose(a.contract(jl,ju,phi),ref,atol=1e-13,rtol=1e-12)


def test_hw_endpoint_validation_and_no_dressed_field():
    o=model((700.,))
    for lo,up in [((-.1,),(0,)),((0,),(1.2,)),((0,0),(0,))]:
        with pytest.raises(ValueError):algebraic_hw_dipole_orders(o,lo,up)
    with pytest.raises(TypeError):algebraic_hw_dipole_orders({},(0,),(1,))
    with pytest.raises(ValueError):algebraic_hw_dipole_orders(o,(0,),(1,),resonance_tolerance_cm=0)


def test_hw_mode_phase_and_proper_cartesian_cycle():
    n=2;w=np.array([400.,730.]);phase=np.array([-1.,1.]);axes=np.array([1,2,0])
    z=np.zeros((3,n,n));z[:,0,1]=[.1,-.15,.2];z[:,1,0]=-z[:,0,1]
    mu=(np.diag([1.2,.9,.7]),np.full((3,3,n),.01),np.full((3,3,n,n),.002))
    f3=np.full((n,)*3,2.);f4=np.full((n,)*4,.3)
    d=(np.array([.7,.2,-.1]),np.full((3,n),.2),np.full((3,n,n),.03),np.full((3,n,n,n),.01))
    base=rectilinear_watson_operators(w,f3,f4,mu,z,d,coordinate_id='base',provenance='phase and proper-axis test')
    f3n=f3*phase[:,None,None]*phase[None,:,None]*phase[None,None,:]
    f4n=f4*phase[:,None,None,None]*phase[None,:,None,None]*phase[None,None,:,None]*phase[None,None,None,:]
    mun=tuple(x[axes][:,axes]*(1 if r==0 else phase if r==1 else phase[:,None]*phase[None,:]) for r,x in enumerate(mu))
    dn=tuple(x[axes]*np.prod(np.array(np.meshgrid(*([phase]*r),indexing='ij')),axis=0) if r else x[axes] for r,x in enumerate(d))
    zn=z[axes]*phase[:,None]*phase[None,:]
    changed=rectilinear_watson_operators(w,f3n,f4n,mun,zn,dn,coordinate_id='changed',provenance='phase and proper-axis test')
    J=np.array(angular_momentum_operators(1))
    phi=np.array([np.diag([.1,.2,.3]),np.diag([.2,-.1,.3]),np.diag([.2j,.1,-.1j])])
    a=algebraic_hw_dipole_orders(base,(0,0),(1,0)).contract(J,J,phi)
    b=algebraic_hw_dipole_orders(changed,(0,0),(1,0)).contract(J[axes],J[axes],phi[axes])
    np.testing.assert_allclose(b,phase[0]*a,atol=1e-13,rtol=1e-12)
