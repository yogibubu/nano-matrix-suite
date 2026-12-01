"""Regression checks for full Dirichlet face energies in confined LOCK grids.

Discrete box spectra are exact references. Mixed harmonic oscillators provide
an independent continuum limit with known normal frequencies.
"""
from __future__ import annotations
import itertools
import numpy as np
import pytest
from scipy.sparse.linalg import LinearOperator,eigsh
from matrix_rovib.lam_rotation import (
    LAMRotationSurface,_apply_confined_kinetic,
    _apply_confined_metric_kinetic,_apply_lam_hamiltonian,
)


def surface(grids,metric,potential=None):
    shape=tuple(len(g) for g in grids);d=len(grids)
    return LAMRotationSurface(
        coordinates=tuple(grids),potential_MHz=np.zeros(shape) if potential is None else potential,
        F_MHz=np.broadcast_to(metric,shape+(d,d)).copy(),
        rho=np.zeros(shape+(3,d)),R_MHz=np.broadcast_to(np.eye(3),shape+(3,3)).copy(),
        periodic=(False,)*d,
    )


@pytest.mark.parametrize('shape',[(5,6),(4,5,6),(3,4,3,4)])
def test_diagonal_metric_equals_sum_of_full_one_axis_fluxes(shape):
    grids=tuple(np.linspace(-1.,1.,n+2)[1:-1] for n in shape)
    q=np.stack(np.meshgrid(*grids,indexing='ij'),axis=-1);d=len(shape)
    metric=np.zeros(shape+(d,d))
    for a in range(d):metric[...,a,a]=1.+.2*a+.1*np.cos(q.sum(axis=-1)+a)
    s=surface(grids,metric);rng=np.random.default_rng(417)
    x=rng.normal(size=(int(np.prod(shape)),3))+1j*rng.normal(size=(int(np.prod(shape)),3))
    actual=_apply_confined_metric_kinetic(s,metric,x)
    expected=sum(_apply_confined_kinetic(s,a,metric[...,a,a],x) for a in range(d))
    np.testing.assert_allclose(actual,expected,rtol=2e-14,atol=2e-12)


@pytest.mark.parametrize('shape',[(5,6),(4,5,6)])
def test_separable_particle_in_box_exact_discrete_spectrum(shape):
    d=len(shape);grids=tuple(np.linspace(-1.-.2*a,1.+.2*a,n+2)[1:-1] for a,n in enumerate(shape));coef=np.array([1.3,.7,1.8][:d]);s=surface(grids,np.diag(coef));n=int(np.prod(shape))
    H=_apply_lam_hamiltonian(s,np.eye(n),potential=np.zeros(n))
    actual=np.linalg.eigvalsh(H)
    expected=sorted(sum(4*coef[a]/(grids[a][1]-grids[a][0])**2*np.sin(k*np.pi/(2*(shape[a]+1)))**2 for a,k in enumerate(state)) for state in itertools.product(*(range(1,size+1) for size in shape)))
    np.testing.assert_allclose(actual,expected,rtol=2e-13,atol=2e-11)


def test_variable_mixed_metric_is_hermitian_positive_and_linear_in_response():
    shape=(3,4,3);d=3;grids=tuple(np.linspace(-1,1,n+2)[1:-1] for n in shape);q=np.stack(np.meshgrid(*grids,indexing='ij'),axis=-1);L=np.broadcast_to(np.eye(d),shape+(d,d)).copy();L[...,1,0]=.15*np.cos(q[...,0]);L[...,2,0]=.1*q[...,1];L[...,2,1]=-.12*q[...,2];metric=L@L.swapaxes(-1,-2)+.4*np.eye(d);s=surface(grids,metric);n=int(np.prod(shape));H=_apply_confined_metric_kinetic(s,metric,np.eye(n))
    np.testing.assert_allclose(H,H.conj().T,rtol=0,atol=1e-12)
    assert np.linalg.eigvalsh(H).min()>0
    rng=np.random.default_rng(91);direction=rng.normal(size=metric.shape);direction=(direction+direction.swapaxes(-1,-2))/2;x=rng.normal(size=(n,2));left=_apply_confined_metric_kinetic(s,metric+direction,x);right=_apply_confined_metric_kinetic(s,metric,x)+_apply_confined_metric_kinetic(s,direction,x)
    np.testing.assert_allclose(left,right,rtol=3e-14,atol=2e-12)


@pytest.mark.parametrize('dimension,counts',[(2,(25,37)),(3,(17,25))])
def test_mixed_harmonic_oscillator_converges_to_analytic_normal_frequencies(dimension,counts):
    d=dimension;F=.5*np.diag([1.,1.1,.9][:d]);F[0,1]=F[1,0]=.065
    if d==3:F[0,2]=F[2,0]=-.04
    H=np.diag([1.1,.9,1.2][:d]);H[0,1]=H[1,0]=.075
    ew,ev=np.linalg.eigh(2*F);root=(ev*np.sqrt(ew))@ev.T;frequencies=np.sqrt(np.linalg.eigvalsh(root@H@root));exact=np.array(sorted(sum((k+.5)*w for k,w in zip(state,frequencies)) for state in itertools.product(range(5),repeat=d)))[:5];errors=[]
    for count in counts:
        grids=tuple(np.linspace(-6.,6.,count+2)[1:-1] for _ in range(d));q=np.stack(np.meshgrid(*grids,indexing='ij'),axis=-1);potential=.5*np.einsum('...i,ij,...j->...',q,H,q);s=surface(grids,F,potential);n=count**d;op=LinearOperator((n,n),matvec=lambda v:_apply_lam_hamiltonian(s,v,potential=potential.ravel()),dtype=np.complex128)
        values=np.sort(eigsh(op,k=5,which='SA',tol=1e-10,v0=np.linspace(1.,2.,n,dtype=complex),return_eigenvectors=False));errors.append(np.max(abs(values-exact)))
        if count==counts[-1]:
            assert abs(values[0]-exact[0])/exact[0]<.03
            np.testing.assert_allclose(values[1:]-values[0],exact[1:]-exact[0],rtol=.05,atol=.005)
    assert errors[1]<.8*errors[0]
