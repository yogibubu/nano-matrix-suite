"""Symmetric nonaxial operators, frame covariance and the physical linear ladder."""
from dataclasses import replace
from itertools import permutations
from math import comb

import numpy as np
import pytest

from matrix_rovib import linear_octic_constants
from matrix_rovib.native_rotor import (
    NativeRotorParameters,angular_momentum_operators,
    angular_polynomial_hamiltonian,rotational_hamiltonian,rotational_energy_levels,
)


def trigonal_terms(angle,coefficient=1e-5):
    out=[]
    for k in range(7):
        c=2*coefficient*comb(6,k)
        c*=(-1)**(k//2)*(np.cos(6*angle) if k%2==0 else np.sin(6*angle))
        if c:out.append((0,6-k,k,float(c)))
    return tuple(out)


@pytest.mark.parametrize('angle',[0.,.17,.43])
def test_trigonal_term_reaches_native_lock_and_is_frame_covariant(angle):
    J=3;coef=1e-5;p=NativeRotorParameters(10000.,2000.,2000.,angular_terms_MHz=trigonal_terms(angle,coef))
    bare=rotational_hamiltonian(replace(p,angular_terms_MHz=()),J)
    expected=np.linalg.eigvalsh(bare).copy();expected[-2:]+=np.array([-720*coef,720*coef])
    np.testing.assert_allclose(rotational_energy_levels(p,J),expected,rtol=0,atol=2e-10)
    assert np.max(abs(rotational_hamiltonian(p,J)-bare))>1e-3


def test_banded_weyl_recurrence_matches_explicit_ordered_words_and_resets_cache():
    J=4;axes=angular_momentum_operators(J);powers=(2,2,4)
    words=set(permutations((0,0,1,1,2,2,2,2)))
    expected=np.zeros((9,9),complex)
    for word in words:
        mat=np.eye(9,dtype=complex)
        for a in word:mat=mat@axes[a]
        expected+=mat/len(words)
    actual=angular_polynomial_hamiltonian(J,((*powers,1.),))
    np.testing.assert_allclose(actual,expected,rtol=2e-12,atol=2e-10)
    doubled=angular_polynomial_hamiltonian(J,((*powers,2.),))
    np.testing.assert_allclose(doubled,2*actual,rtol=1e-13,atol=1e-11)


def test_linear_octic_uses_JJ_minus_ell_squared_and_filters_unphysical_components():
    w=np.array([1000.,1500.]);c=np.array([.0002,-.0001])
    r=linear_octic_constants(w,1.3,c,np.zeros((2,)*3),np.zeros((2,)*4))
    withL=replace(r,H_cm=0.,L_cm=1e-8)
    np.testing.assert_allclose(np.diag(withL.coupled_correction(2,[-2,0,2])),1e-8*np.array([16,1296,16])*29979.2458)
    np.testing.assert_allclose(withL.coupled_correction(1,[-2,0,2]),[[1e-8*16*29979.2458]])
    assert withL.coupled_correction(0,[-1,1]).shape==(0,0)
    with pytest.raises(ValueError,match='J >='):
        withL.hamiltonian(0,ell=1)
    for ell in (-1,1):
        x=3*4-ell*ell
        expected=(r.B_cm*x-r.D_cm*x*x+r.H_cm*x**3+r.L_cm*x**4)*29979.2458
        assert r.hamiltonian(3,ell)[0,0]==pytest.approx(expected)


def test_linear_L_is_phase_and_mode_order_invariant():
    w=np.array([700.,1300.,2200.]);c=np.array([.0002,.0001,-.0001])
    f3=np.zeros((3,)*3);f4=np.zeros((3,)*4)
    for word in set(permutations((0,1,2))):f3[word]=2.4
    for word in set(permutations((0,0,1,2))):f4[word]=.3
    a=linear_octic_constants(w,1.3,c,f3,f4)
    order=[2,0,1];phase=np.array([-1.,1.,-1.])
    ff3=f3[np.ix_(order,order,order)]*phase[:,None,None]*phase[None,:,None]*phase[None,None,:]
    ff4=f4[np.ix_(order,order,order,order)]*phase[:,None,None,None]*phase[None,:,None,None]*phase[None,None,:,None]*phase[None,None,None,:]
    b=linear_octic_constants(w[order],1.3,c[order]*phase,ff3,ff4)
    np.testing.assert_allclose([a.D_cm,a.H_cm,a.L_cm],[b.D_cm,b.H_cm,b.L_cm],rtol=2e-13,atol=1e-28)


def test_lock_does_not_ship_fortran_kernels():
    from pathlib import Path
    import matrix_rovib

    owner = Path(matrix_rovib.__file__).parent
    assert not list(owner.glob('*.F'))
    assert not (owner / '_quartic_beta_backend.py').exists()
