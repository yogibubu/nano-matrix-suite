"""Coordinate changes retain both potential and kinetic information."""
import itertools
import numpy as np
import pytest
from matrix_gf.primitive_reparametrization import PrimitiveReparametrization as Map
from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM
from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,solve_sonic_vpt2
from matrix_trinity.transition_state import TransitionStateField,solve_transition_state_normal_form,transition_state_channel_matrix
from matrix_trinity.transition_state_coordinates import modalize_transition_state


@pytest.mark.parametrize('kind,r,a',[
    ('linear',1.7,0.),('inverse_distance',1.7,0.),
    ('cosine_angle',1.2,0.),('morse_stretch',1.7,1.1)])
def test_unit_tangent_and_inverse_roundtrip(kind,r,a):
    chart=Map((kind,),(r,),(a,));points=np.linspace(r-.2,r+.2,13)[:,None]
    np.testing.assert_allclose(chart.inverse(chart.forward(points)),points,atol=1e-14)
    d=1e-6
    assert (chart.forward([r+d])[0]-chart.forward([r-d])[0])/(2*d)==pytest.approx(1.,rel=1e-9)


@pytest.mark.parametrize('kind,r', [('inverse_distance',1.7),('cosine_angle',1.2),('morse_stretch',1.7)])
def test_nonstationary_potential_chain_rule(kind,r):
    chart=Map((kind,),(r,),(1.1,))
    g,H,C,Q=[np.full((1,)*k,v) for k,v in enumerate([.3,-.07,.02,.11],1)]
    jet=chart.transform_potential_jet(g,H,C,Q)
    q=np.linspace(-.006,.006,25)
    dx=chart.inverse(q[:,None])[:,0]-r
    exact=.3*dx-.07/2*dx**2+.02/6*dx**3+.11/24*dx**4
    poly=sum(t.flat[0]*q**k/__import__('math').factorial(k) for k,t in enumerate(jet,1))
    assert max(abs(exact-poly))<3e-11


def _nf(H,C,Q,G,G1=None,G2=None,U=0.):
    n=len(H);z1=np.zeros((n,)*3);z2=np.zeros((n,)*4)
    source=SonicVPT2Input(H,C,Q,G,z1 if G1 is None else G1,z2 if G2 is None else G2,U,'complete')
    w,c,d,b,e=modalize_transition_state(source)
    c=sum(c.transpose(p) for p in itertools.permutations(range(3)))/6
    d=sum(d.transpose(p) for p in itertools.permutations(range(4)))/24
    return solve_transition_state_normal_form(TransitionStateField(w,c,d,b,e,U,'complete',5000.,'same'))


@pytest.mark.parametrize('kinds,ref,alpha',[
    (('inverse_distance','inverse_distance'),(1.7,1.8),(0.,0.)),
    (('linear','cosine_angle'),(1.7,1.2),(0.,0.)),
    (('inverse_distance','morse_stretch'),(1.7,1.8),(0.,1.1))])
def test_complete_saddle_normal_form_is_coordinate_covariant(kinds,ref,alpha):
    rng=np.random.default_rng(9);H=np.diag([-.05,.12]);C=rng.normal(size=(2,)*3)*.04;Q=rng.normal(size=(2,)*4)*.05
    C=sum(C.transpose(p) for p in itertools.permutations(range(3)))/6
    Q=sum(Q.transpose(p) for p in itertools.permutations(range(4)))/24
    G=np.array([[1.3,-.15],[-.15,.8]])
    chart=Map(kinds,ref,alpha);_,h,c,q=chart.transform_potential_jet(np.zeros(2),H,C,Q)
    g,g1,g2,scalar=chart.transform_metric_jet(G)
    old=_nf(H,C,Q,G);new=_nf(h,c,q,g,g1,g2,scalar*kinetic_scale_cm())
    for I in [-.2,0.,.2]:
        np.testing.assert_allclose(transition_state_channel_matrix(new,I,[[0],[1],[2]]),
            transition_state_channel_matrix(old,I,[[0],[1],[2]]),atol=2e-8,rtol=0)


def test_morse_vpt2_is_exact_in_distance_and_morse_coordinates():
    D=.18;a=1.1;mu=1.3;r=1.7
    H=np.array([[2*D*a*a]]);C=np.array([[[-6*D*a**3]]]);Q=np.array([[[[14*D*a**4]]]])
    G=np.array([[1/mu]]);chart=Map(('morse_stretch',),(r,),(a,))
    _,h,c,q=chart.transform_potential_jet(np.zeros(1),H,C,Q)
    np.testing.assert_allclose(c,0.,atol=1e-14);np.testing.assert_allclose(q,0.,atol=1e-13)
    g,g1,g2,U=chart.transform_metric_jet(G)
    old=solve_sonic_vpt2(SonicVPT2Input(H,C,Q,G,np.zeros((1,)*3),np.zeros((1,)*4),0.))
    new=solve_sonic_vpt2(SonicVPT2Input(h,c,q,g,g1,g2,U*kinetic_scale_cm()))
    omega=np.sqrt(H[0,0]/mu)*HESSIAN_EIGENVALUE_TO_CM
    x=-kinetic_scale_cm()*a*a/(2*mu)
    for model in [old,new]:
        assert model.zero_point_cm==pytest.approx(.5*omega+.25*x,abs=1e-8)
        assert model.fundamentals_cm[0]==pytest.approx(omega+2*x,abs=1e-8)
        assert model.x_matrix_cm[0,0]==pytest.approx(x,abs=1e-8)
        for n in range(9):
            actual=model.zero_point_cm+omega*n+model.x_matrix_cm[0,0]*n*(n+1)
            expected=omega*(n+.5)+x*(n+.5)**2
            assert actual==pytest.approx(expected,abs=1e-8)


@pytest.mark.parametrize('angle',[0.,np.pi,1e-9])
def test_cosine_rejects_a_singular_linear_bend(angle):
    with pytest.raises(ValueError,match='noncollinear'):Map(('cosine_angle',),(angle,))


def test_reciprocal_pole_is_not_crossed():
    with pytest.raises(ValueError,match='pole'):Map(('inverse_distance',),(1.7,)).inverse([1.7])


@pytest.mark.parametrize('kinds',[('inverse_distance','cosine_angle'),('morse_stretch','inverse_distance')])
def test_variable_source_metric_chain_rule(kinds):
    chart=Map(kinds,(1.7,1.2),(1.1,.9));r=np.array(chart.reference)
    G=np.array([[1.2,.1],[.1,.8]])
    A=np.array([[[.1,.03],[-.02,.05]],[[.03,-.01],[.05,.02]]])
    # Enforce the physical first two metric indices.
    A=(A+A.swapaxes(0,1))/2
    B=np.zeros((2,)*4);B[0,0,0,0]=.03;B[1,1,1,1]=.05
    new,g1,g2,_=chart.transform_metric_jet(G,A,B)
    def direct(q):
        x=chart.inverse(q);dx=x-r
        old=G+np.einsum('ijk,k->ij',A,dx)+.5*np.einsum('ijkl,k,l->ij',B,dx,dx)
        factors=[]
        for i,kind in enumerate(kinds):
            factors.append((r[i]/x[i])**2 if kind=='inverse_distance' else
                np.sin(x[i])/np.sin(r[i]) if kind=='cosine_angle' else np.exp(-chart.morse_alpha[i]*dx[i]))
        return old*np.outer(factors,factors)
    h=1e-4;eye=np.eye(2)*h
    for i in range(2):
        np.testing.assert_allclose(g1[:,:,i],(direct(eye[i])-direct(-eye[i]))/(2*h),atol=5e-8)
        for j in range(2):
            d2=(direct(eye[i]+eye[j])-direct(eye[i]-eye[j])-direct(-eye[i]+eye[j])+direct(-eye[i]-eye[j]))/(4*h*h)
            np.testing.assert_allclose(g2[:,:,i,j],d2,atol=1e-7)


def test_complex_and_asymmetric_metric_derivatives_are_rejected():
    chart=Map(('inverse_distance','linear'),(1.7,1.2))
    with pytest.raises(ValueError):chart.transform_metric_jet(np.eye(2,dtype=complex))
    bad=np.zeros((2,)*3);bad[0,1,0]=1.
    with pytest.raises(ValueError):chart.transform_metric_jet(np.eye(2),bad)
