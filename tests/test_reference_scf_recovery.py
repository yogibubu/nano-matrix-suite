"""A numerical SCF restart must retain the electronic convergence criteria."""
from types import SimpleNamespace
import numpy as np
import pytest
from matrix_pyscf.reference_stability import converge_reference_scf


def test_converged_reference_is_used_without_another_electronic_solve():
    mf=SimpleNamespace(converged=True)
    recovered,record=converge_reference_scf(mf)
    assert recovered is mf and not record['recovered']


def test_newton_recovery_retains_orbitals_occupations_and_tolerances():
    calls=[]
    mf=SimpleNamespace(converged=False,mo_coeff=np.eye(2),mo_occ=np.array([2.,1.]),
                       conv_tol=1e-9,conv_tol_grad=3e-5,max_cycle=50)
    solver=SimpleNamespace(converged=False)
    def kernel(coeff,occ):
        calls.append((coeff.copy(),occ.copy()))
        solver.converged=True
    solver.kernel=kernel;mf.newton=lambda:solver
    result,record=converge_reference_scf(mf)
    assert result is solver and record['recovered']
    assert (solver.conv_tol,solver.conv_tol_grad,solver.max_cycle)==(1e-9,3e-5,50)
    np.testing.assert_array_equal(calls[0][0],mf.mo_coeff)
    np.testing.assert_array_equal(calls[0][1],mf.mo_occ)


def test_failed_bounded_recovery_blocks_endpoint_derivatives():
    solver=SimpleNamespace(converged=False,kernel=lambda *args:None)
    mf=SimpleNamespace(converged=False,mo_coeff=np.eye(2),mo_occ=np.ones(2),
        conv_tol=1e-9,conv_tol_grad=None,max_cycle=50,newton=lambda:solver)
    with pytest.raises(RuntimeError,match='bounded Newton restart'):
        converge_reference_scf(mf)
