from types import SimpleNamespace
import numpy as np
from matrix_pyscf.lagrange_response import refine_lagrange_solution


def test_compatible_redundant_response_has_small_original_residual():
    matrix=np.diag([2.,0.,-3.]);rhs=np.array([1.,0.,2.])
    response=SimpleNamespace(conv_rtol=1e-9,conv_atol=1e-9)
    result=refine_lagrange_solution(response,(False,np.zeros(3),rhs,lambda v:matrix@v,np.diag(matrix)))
    assert result[0]
    np.testing.assert_allclose(matrix@result[1],-rhs,atol=1e-9)
    assert response.response_recovery['electronic_state_changed'] is False


def test_incompatible_null_space_is_not_certified_as_a_gradient():
    matrix=np.diag([2.,0.,3.]);rhs=np.array([1.,1.,2.])
    response=SimpleNamespace(conv_rtol=1e-9,conv_atol=1e-9)
    result=refine_lagrange_solution(response,(False,np.zeros(3),rhs,lambda v:matrix@v,np.diag(matrix)))
    assert not result[0]
    assert response.response_recovery['residual_norm'] > .5


def test_minres_success_flag_requires_original_residual_refinement(monkeypatch):
    calls=[]
    def stopped(operator,rhs,**kwargs):
        calls.append(kwargs['rtol'])
        return (rhs+np.full_like(rhs,1e-7) if len(calls)==1 else rhs),0
    monkeypatch.setattr('scipy.sparse.linalg.minres',stopped)
    rhs=np.array([1.,2.]);response=SimpleNamespace(conv_rtol=1e-9,conv_atol=1e-12)
    result=refine_lagrange_solution(response,(False,np.zeros(2),rhs,lambda v:v,np.ones(2)))
    assert result[0] and len(calls)==2 and calls[1]<calls[0]
    assert response.response_recovery['attempts'][0]['residual_norm']>1e-8
    np.testing.assert_array_equal(result[1],-rhs)


def test_native_success_flag_cannot_bypass_original_residual():
    rhs=np.array([1.,2.]);response=SimpleNamespace(conv_rtol=1e-9,conv_atol=1e-12)
    result=refine_lagrange_solution(response,(True,np.zeros(2),rhs,lambda v:v,np.ones(2)))
    assert result[0] and response.response_recovery['solver'].startswith('MINRES')
    np.testing.assert_allclose(result[1],-rhs,atol=1e-12)


def test_closed_shell_gauge_preserves_state_and_matches_energy_derivative():
    import pytest
    pytest.importorskip('pyscf')
    from pyscf import gto, scf, mcpdft, lib
    from matrix_pyscf.lagrange_response import qualified_pdft_gradient
    lib.num_threads(1)
    xyz = np.array([[0., 0., 0.], [0., 1.43, 1.1], [0., -1.43, 1.1]])

    def endpoint(geometry):
        mol = gto.M(atom=list(zip(('O', 'H', 'H'), geometry)), unit='Bohr',
                    basis='sto-3g', verbose=0)
        mf = scf.RHF(mol)
        mf.conv_tol = 1.e-13
        mf.direct_scf_tol = 1.e-15
        mf.kernel()
        assert mf.converged
        mc = mcpdft.CASSCF(mf, 'tBP86', 1, 2, grids_level=3)
        mc.chkfile = None
        mc.kernel()
        assert mc.converged
        return mc

    mc = endpoint(xyz)
    original_mo, original_ci = mc.mo_coeff.copy(), mc.ci.copy()
    original_energy = mc.e_tot
    response = qualified_pdft_gradient(mc)
    response.conv_atol = response.conv_rtol = 1.e-9
    force = response.kernel()
    assert response.converged
    proof = response.response_recovery['orbital_response_gauge']
    assert proof['removed_redundant_core_active_rotations'] == mc.ncore
    assert proof['retained_occupied_virtual_rotations'] == (mc.ncore+1)*(mc.mo_coeff.shape[1]-mc.ncore-1)
    np.testing.assert_array_equal(mc.mo_coeff, original_mo)
    np.testing.assert_array_equal(mc.ci, original_ci)
    assert mc.e_tot == original_energy
    step = 2.e-4
    plus, minus = xyz.copy(), xyz.copy()
    plus[1, 1] += step
    minus[1, 1] -= step
    derivative = (endpoint(plus).e_tot-endpoint(minus).e_tot)/(2*step)
    assert abs(force[1, 1]-derivative) < 1.e-5


def test_linear_open_shell_uses_native_abelian_representation(tmp_path):
    import pytest
    pytest.importorskip('pyscf')
    from matrix_pyscf.mcpdft_points import mcpdft_endpoint_point
    record = mcpdft_endpoint_point(('O', 'H'), [[0., 0., 0.], [0., 0., .972]],
        basis='sto-3g', charge=0, multiplicity=2, active_orbitals=1, active_electrons=1,
        ontop_functional='tBP86', processors=1, grids_level=3,
        checkpoint=tmp_path/'reference.chk')
    assert record['detected_symmetry'] == 'Coov'
    assert record['calculation_symmetry'] == 'C2v'
    assert record['electronic_symmetry_representation']['automatic'] is True
    assert record['reference_force_precision']['qualified'] is True
    assert record['reference_internal_stability']['internally_stable'] is True
    assert record['active_orbitals'] == record['active_electrons'] == 1
