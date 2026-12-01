"""Analytic coupled-saddle proof and multidimensional action matching."""
from dataclasses import replace
from itertools import permutations,product
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from matrix_gf.saddle_path_jet import saddle_irc_potential_jet
from matrix_kinetics.advanced_tunneling import SCTPath,kinetic_scale_cm
from matrix_kinetics.barrier_completion import (
    NormalFormChannelAction,SCTSTPathCompletion,sct_local_action_overlap,
)
from matrix_trinity.transition_state import (
    TransitionStateField,solve_transition_state_normal_form,transition_state_channel_matrix,
)


@pytest.mark.parametrize('lam,omega,g,d',[
    (l,w,g,d) for l,w in [(1.,3.),(2.,3.),(1.,10.)]
    for g in [-.7,.3] for d in [0.,.4]])
def test_exact_cubic_curvature_sector_quantum_normal_form(lam,omega,g,d):
    C=np.zeros((2,)*3);D=np.zeros((2,)*4)
    for key in set(permutations((0,0,1))):C[key]=g
    D[0,0,0,0]=d
    nf=solve_transition_state_normal_form(TransitionStateField([-lam,omega],C,D,
        barrier_energy_cm=100.,basis_id='coupled'))
    denominator=omega*omega+4*lam*lam
    for n in [0,1,2]:
        J=n+.5
        A=100.+omega*J+3*g*g*omega/(64*denominator)-d/64
        B=lam-g*g*lam*J/(2*denominator)
        Q=d/16-g*g*(3*omega*omega+8*lam*lam)/(16*omega*denominator)
        for I in [-.2,0.,.3]:
            assert transition_state_channel_matrix(nf,I,[[n]])[0,0].real==pytest.approx(A+B*I+Q*I*I,abs=1.e-12)


@pytest.mark.parametrize('g',[-.3,.1,.7])
def test_irc_jet_chain_rule_and_rotation(g):
    H=np.diag([-1.,9.,16.]);C=np.zeros((3,)*3);D=np.zeros((3,)*4)
    for key in set(permutations((0,0,1))):C[key]=g
    C[0,0,0]=.13;D[0,0,0,0]=.8
    jet=saddle_irc_potential_jet(H,C,D,tangent=[1.,0.,0.])
    assert jet['curvature'][1]==pytest.approx(-g/11)
    k=jet['curvature'];t=jet['tangent']
    # Taylor coefficient of V along any unit-speed curve with this curvature.
    from numpy.polynomial import Polynomial as P
    curve=[P([0,t[i],k[i]/2,-np.dot(k,k)*t[i]/6]) for i in range(3)]
    potential=P([0.])
    for ids in np.ndindex(H.shape):potential+=H[ids]/2*curve[ids[0]]*curve[ids[1]]
    for ids in np.ndindex(C.shape):potential+=C[ids]/6*curve[ids[0]]*curve[ids[1]]*curve[ids[2]]
    for ids in np.ndindex(D.shape):potential+=D[ids]/24*curve[ids[0]]*curve[ids[1]]*curve[ids[2]]*curve[ids[3]]
    assert potential.coef[3]*6==pytest.approx(jet['potential_third_cm'])
    assert potential.coef[4]*24==pytest.approx(jet['potential_fourth_cm'])
    U,_=np.linalg.qr(np.random.default_rng(72).normal(size=(3,3)))
    rotated=saddle_irc_potential_jet(U.T@H@U,
        np.einsum('ijk,ia,jb,kc->abc',C,U,U,U),
        np.einsum('ijkl,ia,jb,kc,ld->abcd',D,U,U,U,U),tangent=U.T@t)
    assert rotated['potential_fourth_cm']==pytest.approx(jet['potential_fourth_cm'],abs=1.e-12)
    np.testing.assert_allclose(U@rotated['curvature'],k,atol=1.e-14)


def local_curved_model():
    C=np.zeros((2,)*3)
    C[0,0,1]=C[0,1,0]=C[1,0,0]=4.
    D=np.zeros((2,)*4);D[0,0,0,0]=.5
    nf=solve_transition_state_normal_form(TransitionStateField([-100.,500.],C,D,
        barrier_energy_cm=1000.,basis_id='matching-ground'))
    local=NormalFormChannelAction(nf,[[0],[1],[2]])
    K=kinetic_scale_cm()
    # Nonconstant effective mass: tests must retain both its derivatives.
    mass0=.6
    common,diag=sct_local_action_overlap(top_cm=1250.,potential_second_cm=-2000.,
        potential_third_cm=300.,potential_fourth_cm=16000.,mass_ratio=mass0,
        mass_first=.1*mass0,mass_second=.11*mass0,basis_id='matching-ground')
    grid=np.linspace(-12.,12.,40001)
    potential=lambda s:250+1000/np.cosh(s)**2*(1+.05*np.tanh(s)**3)
    mass=lambda s:mass0*np.exp(.1*np.tanh(s)+.05*np.tanh(s)**2)
    path=SCTPath(grid,potential(grid),mass(grid),np.ones(len(grid)),np.ones(len(grid)),
        'harmonic_transverse_ground_state','matching-ground','curvilinear_surface')
    hybrid=SCTSTPathCompletion(local,path,1100.,1200.,True,common)
    def exact_action(E):
        l=brentq(lambda s:potential(s)-E,-12.,0.)
        r=brentq(lambda s:potential(s)-E,0.,12.)
        return quad(lambda s:np.sqrt(max(0.,2*mass(s)*(potential(s)-E)/K)),l,r,
                    epsabs=1.e-12,epsrel=1.e-12)[0]
    return local,common,hybrid,exact_action


def test_overlap_matches_true_action_through_second_order_in_energy():
    local,common,hybrid,exact=local_curved_model()
    errors=[]
    for depth in [10.,5.,2.5]:
        E=1250.-depth
        error=exact(E)-common.action(E)
        # With w=1 the hybrid-minus-full-QNF action is exactly this remainder.
        assert hybrid.action(E)-local.action(E)==pytest.approx(error,abs=2.e-8)
        errors.append(abs(error))
    assert 7.5<errors[0]/errors[1]<8.5
    assert 7.5<errors[1]/errors[2]<8.5


def test_full_normal_form_scalar_and_channel_support_are_preserved():
    local,common,hybrid,_=local_curved_model()
    assert local.top_cm!=common.top_cm
    assert hybrid.action(1250.)==pytest.approx(local.action(1250.),abs=1.e-13)
    assert hybrid.metadata()['local_model']=='multidimensional_QNF4_channel'
    with pytest.raises(ValueError,match='outside'):
        local.action(local.lower_support_cm-1.)
    with pytest.raises(ValueError,match='lowest'):
        replace(hybrid,local=replace(local,channel=1,action_interval=(-10.,2.)),matching_low_cm=1200.,matching_high_cm=1220.)


def test_complete_multidimensional_coordinate_change_preserves_matched_action():
    path=Path(__file__).resolve().parents[1]/'docs/reports/curvilinear_sctst_validation_20261024/validate.py'
    spec=importlib.util.spec_from_file_location('matching_coordinate_models',path)
    models=importlib.util.module_from_spec(spec);spec.loader.exec_module(models)
    basis=list(product(range(2),repeat=2))
    actions=[]
    for chart in ['rectilinear','curvilinear']:
        nf=models.solve(chart=chart,frequencies=(500.,900.),bends=(.04,-.03),residual_cubic=2.)
        local=NormalFormChannelAction(nf,basis,action_interval=(-1.,1.))
        actions.append([local.action(E) for E in [3680.,3700.,3720.]])
    np.testing.assert_allclose(*actions,rtol=0,atol=2.e-12)
