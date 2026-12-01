import numpy as np
import pytest
from scipy.linalg import null_space
from matrix_kinetics.master_equation import StateMeasure,MasterEquationBuilder,BathCoupledEquation,ExponentialDownOperator
from matrix_kinetics.master_equation.reductions import low_eigenvalue_reduction
from matrix_kinetics.master_equation.states import C_CM_S


def problem(frequency=100):
    a=StateMeasure('A',[50,150,250],[100]*3,np.log([1,2,3]),'zero',('SAM',))
    b=StateMeasure('B',a.energy_cm,a.width_cm,a.log_counts+np.log(2),'zero',a.sectors)
    builder=MasterEquationBuilder([a,b],300)
    builder.add_isomerization('A','B',[0,1,2],[0,1,2],np.array([.01,.03,.08])*np.exp(a.log_counts)/(100*C_CM_S))
    builder.add_sink('A','P',[.1,.2,.4]).add_sink('B','Q',[.2,.4,.8])
    return BathCoupledEquation(builder.build(),[(s.well,ExponentialDownOperator(s,300,200,frequency)) for s in (a,b)])


def test_projected_schur_matches_independent_dense_elimination():
    eq=problem(100)
    actual=low_eigenvalue_reduction(eq)
    M=np.column_stack([eq.generator@v for v in np.eye(6)])
    R=np.array([[1,1,1,0,0,0],[0,0,0,1,1,1]],float)
    E=np.zeros((6,2))
    for i,s in enumerate(eq.blocks):
        p=np.exp(s.thermal_log_weights(300));E[i*3:(i+1)*3,i]=p/p.sum()
    Q=np.eye(6)-E@R;B=null_space(R);L=np.linalg.pinv(B)
    D=L@Q@M@B;C=L@Q@M@E
    embedded=E-B@np.linalg.solve(D,C)
    expected=R@M@embedded
    np.testing.assert_allclose(actual.zero_frequency_rates_s1,expected,atol=1e-11)
    assert actual.fast_solve_residual<1e-9
    assert actual.conservation_relative<1e-10
    assert actual.valid


def test_first_resolvent_moment_improves_molecular_mode_approximation():
    eq=problem(30)
    reference=eq.chemical_modes()
    assert reference.valid
    zero=low_eigenvalue_reduction(eq,order=0)
    one=low_eigenvalue_reduction(eq,order=1)
    error0=max(abs(zero.eigenvalues_s1-reference.eigenvalues_s1[:2]))
    error1=max(abs(one.eigenvalues_s1-reference.eigenvalues_s1[:2]))
    assert error1<error0*.1
    assert one.eigen_residual<zero.eigen_residual
    assert one.valid
    np.testing.assert_allclose(one.rates_s1.sum(axis=0)+sum(one.product_rates_s1.values()),0,atol=1e-11)


def test_projection_rejects_invalid_controls_and_uncertified_approximation():
    with pytest.raises(ValueError): low_eigenvalue_reduction(problem(),order=2)
    result=low_eigenvalue_reduction(problem(1),approximation_tolerance=1e-8)
    assert not result.valid
    assert result.rates_s1 is None and result.product_rates_s1 is None


def test_fast_intrawell_collisions_preserve_small_projected_chemical_fluxes():
    eq=problem(1e9)
    actual=low_eigenvalue_reduction(eq)
    E=np.zeros((6,2))
    for i,s in enumerate(eq.blocks):
        p=np.exp(s.thermal_log_weights(300));E[i*3:(i+1)*3,i]=p/p.sum()
    R=np.array([[1,1,1,0,0,0],[0,0,0,1,1,1]],float)
    high_pressure=R@(eq.chemical.generator@E)
    np.testing.assert_allclose(actual.zero_frequency_rates_s1,high_pressure,rtol=2e-9,atol=1e-12)
    assert actual.conservation_relative<1e-12
    assert all(np.all(row>=0) for row in actual.product_rates_s1.values())
