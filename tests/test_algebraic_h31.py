"""Literal molecular H31 formulas against the independent operator contact."""
from itertools import permutations, product
from math import factorial

import numpy as np
import pytest

from matrix_rovib import rectilinear_h31_algebraic
from matrix_rovib.algebraic_h31 import h31_normal_coefficients
from matrix_trinity.normal_rovib import rectilinear_watson_operators, h31_contact


def primitive_fixture(w):
    n=len(w);rng=np.random.default_rng(83+n)
    raw=rng.normal(size=(n,)*3)
    f=sum(raw.transpose(p) for p in permutations(range(3)))/factorial(3)
    inertia=np.array([5.,8.,12.]);kin=2.
    di=rng.normal(size=(n,3,3))*.01;di=(di+di.swapaxes(1,2))/2
    z=rng.normal(size=(3,n,n))*.1;z=z-z.swapaxes(1,2)
    words=np.repeat(np.array(list(product(range(n),repeat=3)),dtype=np.int64),8,axis=0)
    signs=np.tile(np.array(list(product((-1,1),repeat=3))), (n**3,1))
    return np.array(w),f,z,inertia,di,kin,words,signs


@pytest.mark.parametrize('w',[(400.,730.),(400.,800.),(500.,500.),(400.,730.,1130.),(510.,730.,1100.)])
def test_molecular_h31_matches_all_operator_coefficients(w):
    w,f,z,ii,di,kin,words,signs=primitive_fixture(w);n=len(w)
    result=rectilinear_h31_algebraic(w,f,z,ii,di,kin,words,signs)
    inv=np.diag(1/ii);mu0=kin*inv
    mu1=np.stack([-kin*inv@x@inv for x in di],axis=2)
    operators=rectilinear_watson_operators(w,f,np.zeros((n,)*4),
        (mu0,mu1,np.zeros((3,3,n,n))),z,
        (np.zeros(3),np.zeros((3,n)),np.zeros((3,n,n)),np.zeros((3,n,n,n))),
        coordinate_id='h31-independent-control',provenance='molecular primitive regression')
    reference=h31_contact(operators)
    normal=h31_normal_coefficients(result,n)
    for axis,old in enumerate(reference.pre_elimination):
        keys=set(old.terms)|set(normal[axis])
        np.testing.assert_allclose([normal[axis].get(k,0) for k in keys],
            [old.terms.get(k,0) for k in keys],rtol=1e-11,atol=1e-17)


def test_h31_mode_order_phase_and_cyclic_body_axes():
    w,f,z,ii,di,kin,words,signs=primitive_fixture((510.,730.,1100.))
    original=rectilinear_h31_algebraic(w,f,z,ii,di,kin,words,signs)
    order=np.array([2,0,1]);inverse=np.argsort(order);phase=np.array([1.,-1.,-1.])
    ff=f[np.ix_(order,order,order)]*np.einsum('i,j,k->ijk',phase,phase,phase)
    zz=z[:,order][:,:,order]*phase[None,:,None]*phase[None,None,:]
    dd=di[order]*phase[:,None,None]
    target=inverse[words]
    changed=rectilinear_h31_algebraic(w[order],ff,zz,ii,dd,kin,target,signs)
    np.testing.assert_allclose(changed.total_imaginary_cm,
        original.total_imaginary_cm*phase[target].prod(axis=1)[:,None],rtol=1e-11,atol=1e-17)
    axes=np.array([1,2,0])
    rotated=rectilinear_h31_algebraic(w,f,z[axes],ii[axes],di[:,axes][:,:,axes],kin,words,signs)
    np.testing.assert_allclose(rotated.total_imaginary_cm,original.total_imaginary_cm[:,axes],rtol=1e-11,atol=1e-17)


def test_h31_potential_and_inertia_channels_remain_separate():
    w,f,z,ii,di,kin,words,signs=primitive_fixture((400.,730.))
    full=rectilinear_h31_algebraic(w,f,z,ii,di,kin,words,signs)
    no_force=rectilinear_h31_algebraic(w,0*f,z,ii,di,kin,words,signs)
    no_geometry=rectilinear_h31_algebraic(w,f,z,ii,0*di,kin,words,signs)
    np.testing.assert_array_equal(no_force.induced_imaginary_cm,0*full.induced_imaginary_cm)
    np.testing.assert_array_equal(no_geometry.direct_imaginary_cm,0*full.direct_imaginary_cm)
    np.testing.assert_array_equal(no_force.direct_imaginary_cm,full.direct_imaginary_cm)
    np.testing.assert_array_equal(no_geometry.induced_imaginary_cm,full.induced_imaginary_cm)
