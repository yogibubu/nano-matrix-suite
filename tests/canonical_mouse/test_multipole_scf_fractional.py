"""Finite-occupation fixed points and safeguards against invalid secants."""
import numpy as np
import pytest
from scipy.linalg import eigh
from matrix_gfn2.density_solver import DensityBuildResult
from matrix_gfn2.scc import fermi_occupations
from matrix_gfn2 import multipole_scf as owner


def model(rejections):
    def state(p):
        if not .05<float(p[0,0])<1.95:
            rejections.append(float(p[0,0]))
            raise ValueError('D4 effective nuclear charge plus partial charge must be positive')
        h=np.diag([-.00005,.00005]);q=p-np.eye(2)
        return h+.001*q,float(np.sum(h*p)+.0005*np.sum(q*q))
    def diagonalize(f):
        e,c=eigh(f);o=fermi_occupations(e,2,temperature_kelvin=300.)
        return DensityBuildResult((c*o)@c.T,'diagonalization',0,False,0.,
                                  orbital_energies=e,orbital_coefficients=c)
    return state,diagonalize


def solve(state,diagonalize):
    for step in owner.multipole_broyden_steps(np.diag([1.7,.3]),state,diagonalize,
                                             lambda p:p.ravel(),100,damping=.3):
        if step.moment_residual<1e-8:return step
    raise AssertionError('Fractional-occupation fixed point did not converge')


def test_fractional_occupation_charge_and_fixed_point():
    rejected=[];state,diagonalize=model(rejected);r=solve(state,diagonalize)
    np.testing.assert_allclose(np.trace(r.orbitals.density),2.,atol=1e-12)
    values=np.linalg.eigvalsh(r.orbitals.density)
    assert np.all((values>.1)&(values<1.9))
    np.testing.assert_allclose(diagonalize(state(r.orbitals.density)[0]).density,
                               r.orbitals.density,atol=1e-8)


def test_invalid_secant_is_reduced_without_changing_the_functional(monkeypatch):
    rejected=[];state,diagonalize=model(rejected)
    original=owner.linalg.solve;calls=0
    def ill_conditioned_once(*a,**kw):
        nonlocal calls
        calls+=1
        value=original(*a,**kw)
        return value*1e8 if calls==1 else value
    monkeypatch.setattr(owner.linalg,'solve',ill_conditioned_once)
    r=solve(state,diagonalize)
    assert rejected
    assert r.moment_residual<1e-8


def test_unrelated_functional_errors_are_not_hidden():
    state,diagonalize=model([])
    def bad(p):raise ValueError('Unexpected integral error')
    with pytest.raises(ValueError,match='Unexpected integral error'):
        solve(bad,diagonalize)


def test_finite_temperature_gapped_reference_keeps_newton_acceleration():
    energies=np.array([-.5,.5]);coefficients=np.eye(2)
    occupations=fermi_occupations(energies,2,temperature_kelvin=300.)
    state=DensityBuildResult(np.diag(occupations),'diagonalization',0,False,0.,
                            orbital_energies=energies,orbital_coefficients=coefficients)
    f=np.array([[-.5,.01],[.01,.5]])
    zero=owner.newton_scc_orbitals(state,2,lambda p:f)
    warm=owner.newton_scc_orbitals(state,2,lambda p:f,temperature_kelvin=300.)
    assert warm is not None and zero is not None
    np.testing.assert_allclose(warm.density,zero.density,atol=1e-14)
    np.testing.assert_allclose(np.trace(warm.density),2.,atol=1e-13)
    np.testing.assert_allclose(warm.density@warm.density,2*warm.density,atol=1e-13)


def test_fractional_reference_cannot_enter_projector_newton_solver():
    energies=np.array([-.00005,.00005])
    occupations=fermi_occupations(energies,2,temperature_kelvin=300.)
    state=DensityBuildResult(np.diag(occupations),'diagonalization',0,False,0.,
                            orbital_energies=energies,orbital_coefficients=np.eye(2))
    def forbidden(p):
        raise AssertionError('Fractional reference reached the projector solver')
    assert owner.newton_scc_orbitals(state,2,forbidden,temperature_kelvin=300.) is None
