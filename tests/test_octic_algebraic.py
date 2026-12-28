"""Independent scalar leading-octic identity and LOCK ladder selection rules."""
from dataclasses import replace

import numpy as np
import pytest

from matrix_rovib import QuarticBetaPrimitives, rectilinear_octic_constants
from matrix_rovib.native_rotor import NativeRotorParameters, centrifugal_distortion_operators


def linear_inertia_fixture():
    # One parallel displacement embedded in an axially invariant rotor.
    # I_perp/Ie=1+eta*q+2*B*q^2/w, exactly the Aliev linear model.
    w,B,eta,kin=1000.,1.2,.03,2.
    rot=np.array([3.,B,B]);I0=kin/(2*rot);theta=4*B/w
    m1=np.diag([0,eta*I0[1],eta*I0[2]])[None]
    m2=np.diag([0,theta*I0[1],theta*I0[2]])[None,None]
    b1=np.diag([0,-eta*B,-eta*B])[None]
    b2=np.diag([0,B*(2*eta**2-theta),B*(2*eta**2-theta)])[None,None]
    f3,f4=.7,.03
    p=QuarticBetaPrimitives([w],rot,np.array([[[f3]]]),np.array([[[[f4]]]]),
        np.zeros((3,1,1)),b1,b2,None,m1,m2,kin)
    c=B*eta/w;D=w*c*c/2
    r=4*w*c*(D/B-B*B/(w*w))+f3*c*c/2
    L=-8*D**3/B**2+f4*c**4/24+8*B*D*c*c/w-r*r/(2*w)
    return p,L


@pytest.mark.parametrize('red,conv',[('A','native'),('S','native'),('S','gaussian')])
def test_leading_octic_has_exact_aliev_linear_limit(red,conv):
    p,L=linear_inertia_fixture();out=rectilinear_octic_constants(p,reduction=red,convention=conv)
    np.testing.assert_allclose(out.octic_cm[:5],L*np.array([1,-4,6,-4,1]),rtol=2e-12,atol=1e-27)
    np.testing.assert_array_equal(out.octic_cm[5:],np.zeros(4))
    flipped=replace(p,cubic_cm=-p.cubic_cm,m1=-p.m1,b1_cm=-p.b1_cm)
    np.testing.assert_allclose(rectilinear_octic_constants(flipped,reduction=red,convention=conv).octic_cm,out.octic_cm,rtol=1e-12,atol=1e-27)


@pytest.mark.parametrize('index,delta,power',[(5,2,3),(6,4,2),(7,6,1),(8,8,0)])
def test_nine_s_octics_have_the_fortran_lock_ladder_channels(index,delta,power):
    J=6;jj=J*(J+1);matrix=centrifugal_distortion_operators(J,'S','Ir')[12+index]
    expected=np.zeros_like(matrix)
    for K in range(-J,J-delta+1):
        value=jj**power
        for k in range(K,K+delta):value*=np.sqrt(jj-k*(k+1))
        expected[K+J,K+J+delta]=value;expected[K+J+delta,K+J]=value
    np.testing.assert_allclose(matrix,expected,rtol=1e-13,atol=1e-7)


def test_octic_result_feeds_lock_and_preserves_lower_constants():
    p,_=linear_inertia_fixture();r=rectilinear_octic_constants(p)
    g=NativeRotorParameters(90000.,36000.,36000.,reduction='A',quartic_MHz=(-.1,-.2,-.3,0.,0.))
    e=r.apply_to_lock(g)
    assert e.quartic_MHz==g.quartic_MHz and e.sextic_MHz==g.sextic_MHz
    np.testing.assert_allclose(e.octic_MHz,r.octic_MHz)
    assert g.octic_MHz==(0.,)*9
    with pytest.raises(ValueError,match='matching native'):
        rectilinear_octic_constants(p,convention='gaussian').apply_to_lock(g)


def test_four_distinct_force_term_contributes_with_its_full_multiplicity():
    from itertools import permutations
    n=4;w=np.array([1000.,1200.,1600.,2100.]);B=1.2;rot=np.array([3.,B,B]);kin=2.
    eta=np.array([.03,-.05,.04,.06]);I0=kin/(2*rot)
    m1=np.array([np.diag([0,e*I0[1],e*I0[2]]) for e in eta])
    m2=np.zeros((n,n,3,3));b1=np.array([np.diag([0,-e*B,-e*B]) for e in eta])
    b2=np.array([[np.diag([0,2*e*f*B,2*e*f*B]) for f in eta] for e in eta])
    p=QuarticBetaPrimitives(w,rot,np.zeros((n,)*3),np.zeros((n,)*4),
        np.zeros((3,n,n)),b1,b2,None,m1,m2,kin)
    f4=np.zeros((n,)*4)
    for word in permutations(range(n)):f4[word]=17.
    a=rectilinear_octic_constants(p);b=rectilinear_octic_constants(replace(p,quartic_cm=f4))
    expected=17.*np.prod(B*eta/w)
    np.testing.assert_allclose(b.octic_cm-a.octic_cm,expected*np.array([1,-4,6,-4,1,0,0,0,0]),rtol=2e-9,atol=1e-27)
    assert np.count_nonzero(f4)==24


def test_force_sensitivity_matches_independent_linear_aliev_derivatives():
    from matrix_rovib.octic_algebraic import octic_force_sensitivity
    p, expected = linear_inertia_fixture()
    result = octic_force_sensitivity(p)
    w, B, eta = 1000., 1.2, .03
    c = B*eta/w
    D = w*c*c/2
    r = 4*w*c*(D/B-B*B/(w*w)) + .7*c*c/2
    projection = np.array([1,-4,6,-4,1,0,0,0,0])
    np.testing.assert_allclose(result.cubic_jacobian[0],
        -r*c*c/(2*w)*projection, rtol=2e-10, atol=1e-27)
    np.testing.assert_allclose(result.quartic_jacobian[0],
        c**4/24*projection, rtol=2e-10, atol=1e-27)
    np.testing.assert_allclose(result.total_cm, expected*projection,
        rtol=2e-12, atol=1e-27)
    np.testing.assert_allclose(result.quartic_contributions_cm.sum(axis=0),
        result.quartic_cm, rtol=2e-10, atol=1e-27)
    np.testing.assert_allclose(result.kinematic_cm+result.cubic_linear_cm+
        result.cubic_quadratic_cm+result.quartic_cm, result.total_cm,
        rtol=2e-12, atol=1e-27)
