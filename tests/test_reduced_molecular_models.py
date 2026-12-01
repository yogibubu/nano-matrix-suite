"""Reduced-surface metric/measure checks and separate regularization safeguards."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
from reduced_molecular_models import polynomial_jet, metric_jet, align_eckart, KANG
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
from matrix_trinity import TransitionStateField, solve_transition_state_normal_form, transition_state_channel_matrix


def test_degree_four_polynomial_derivatives_and_tensor_symmetry():
    def fun(q):
        x,y=q
        return 125000.-50*x*x+75*y*y+4*x*x*y+3*x*y*y+2*x**4+.7*x*x*y*y
    (g,h,c,q),res=polynomial_jet(fun,2,.24)
    np.testing.assert_allclose(g,0.,atol=1e-7)
    np.testing.assert_allclose(h,np.diag([-100.,150.]),atol=1e-6)
    assert c[0,0,1]==pytest.approx(8.,abs=2e-5)
    assert c[0,1,1]==pytest.approx(6.,abs=2e-5)
    assert q[0,0,0,0]==pytest.approx(48.,abs=1e-4)
    assert q[0,0,1,1]==pytest.approx(2.8,abs=1e-4)
    assert res<1e-8


def test_intrinsic_measure_restores_nonlinear_coordinate_equivalence():
    lam,b=100.,.1
    scale=np.sqrt(KANG/lam)
    embedding=lambda z:np.array([[scale*(z[0]+b*z[0]**2),0.,0.]])
    G,G1,G2,scalar=metric_jet(embedding,np.ones(1),1,step=.002)
    assert scalar==pytest.approx(-2.5*lam*b*b,abs=2e-5)
    field=SonicVPT2Input(np.array([[-lam]])/CM_PER_HARTREE,
        np.full((1,)*3,-6*lam*b)/CM_PER_HARTREE,
        np.full((1,)*4,-12*lam*b*b)/CM_PER_HARTREE,G,G1,G2,scalar)
    modal=TransitionStateField.from_trinity(field)
    nf=solve_transition_state_normal_form(modal)
    for action in [-.4,0.,.4]:
        actual=transition_state_channel_matrix(nf,action,np.empty((1,0),int))[0,0].real
        assert actual==pytest.approx(lam*action,abs=2e-4)


def test_eckart_alignment_removes_only_rigid_motion():
    rng=np.random.default_rng(814);reference=rng.normal(size=(6,3));masses=np.arange(1.,7.)
    rotation,_=np.linalg.qr(rng.normal(size=(3,3)))
    if np.linalg.det(rotation)<0:rotation[:,0]*=-1
    moved=reference@rotation+[.4,-.7,1.8]
    np.testing.assert_allclose(align_eckart(moved,reference,masses),reference,atol=3e-15)


def test_transverse_resonance_is_retained_at_exact_degeneracy():
    from matrix_trinity.hdc_continuous import complete_continuous_hdc_normal_form
    cubic=np.array([[0.,2.],[2.,0.]])
    result=complete_continuous_hdc_normal_form([100.,100.],cubic,np.zeros((2,2)),workers=1)
    np.testing.assert_allclose(result.energies_cm,[98.,102.],atol=1e-12)


def test_certified_domain_excludes_spurious_high_occupation_branch():
    from matrix_sentinel.quantum_wang_landau import _certified_polynomial_cutoff
    from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
    cutoff,_=_certified_polynomial_cutoff(np.array([100.]),np.array([[-2.]]),None,100)
    assert cutoff==25
    model=HDCPolynomialEnergy(0.,[100.],[[-2.]])
    levels=model.energies(np.arange(101)[:,None])
    assert np.all(np.diff(levels[:cutoff+1])>0)
    assert levels[100]<levels[0]  # Fictitious branch exists in unregularized extrapolation.
    assert levels[cutoff+1]-levels[cutoff]==0
