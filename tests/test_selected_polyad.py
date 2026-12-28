"""Selected polyads retain distant mixing without closing entire components."""
import numpy as np
import pytest
from scipy.linalg import eigh

from matrix_trinity.selected_polyad import solve_selected_polyad, solve_selected_gvpt2_polyad


def test_infinite_connected_chain_is_not_enumerated():
    seen = []
    def neighbors(state):
        n = state[0]; seen.append(n)
        return {(m,):.05 for m in (n-1, n+1) if m >= 0}
    result = solve_selected_polyad([(0,)], lambda s:float(s[0]+1), neighbors, 1,
        residual_tolerance_cm=1e-7, additions_per_iteration=1)
    assert result['converged']
    assert len(seen) < 10
    assert len(seen) == len(set(seen))
    h = np.diag(np.arange(1., 31.))+np.diag(np.full(29,.05),1)+np.diag(np.full(29,.05),-1)
    expected = eigh(h, eigvals_only=True)[0]
    assert abs(result['energies_cm'][0]-expected) < 1e-10


def test_complex_resonant_pair_and_distant_partner_match_dense_reference():
    h = np.array([[1, .3j, .2], [-.3j, 1.0001, .4], [.2, .4, 100]],complex)
    def neighbors(s):
        j=s[0]
        return {(i,):h[i,j] for i in range(3) if i!=j and h[i,j]!=0}
    result=solve_selected_polyad([(0,),(1,)],lambda s:h[s[0],s[0]],neighbors,2,
        residual_tolerance_cm=1e-10,additions_per_iteration=1)
    assert result['converged']
    np.testing.assert_allclose(result['energies_cm'],eigh(h,eigvals_only=True)[:2],atol=1e-12)
    order=result['states'][:,0]
    residual=h[np.ix_(order,order)]@result['coefficients']-result['coefficients']*result['energies_cm']
    assert np.linalg.norm(residual)<1e-10


def test_resource_limit_never_reports_convergence():
    result=solve_selected_polyad([(0,)],lambda s:1.+s[0],
        lambda s:{(1-s[0],):.3},1,maximum_states=1,residual_tolerance_cm=1e-8)
    assert not result['converged']
    assert result['residuals_cm'][0] == pytest.approx(.3)


def test_nonhermitian_columns_are_rejected():
    with pytest.raises(ValueError,match='Non-Hermitian'):
        solve_selected_polyad([(0,),(1,)],lambda s:float(s[0]),
            lambda s:{(1-s[0],):1.+s[0]},1)


def test_workspace_guard_precedes_dense_allocation():
    with pytest.raises(MemoryError,match='workspace'):
        solve_selected_polyad([(0,),(1,)],lambda s:float(s[0]),lambda s:{},1,
                              maximum_workspace_bytes=1)


def test_targeted_excited_roots_do_not_turn_into_lowest_roots_on_expansion():
    h=np.diag([0.,1.,50.,51.,100.])
    h[0,2]=h[2,0]=.3
    h[1,3]=h[3,1]=.4
    def neighbors(s):
        j=s[0];return {(i,):h[i,j] for i in range(len(h)) if i!=j and h[i,j]!=0}
    result=solve_selected_polyad([(2,),(3,)],lambda s:h[s[0],s[0]],neighbors,2,
        target_energy_cm=50.5,residual_tolerance_cm=1e-9,additions_per_iteration=2)
    assert result['converged']
    exact=eigh(h,eigvals_only=True)
    np.testing.assert_allclose(result['energies_cm'],exact[2:4],atol=1e-11)


def test_sparse_interior_roots_and_operator_adapter():
    class Operator:
        @staticmethod
        def diagonal(s):return float(s[0])
        @staticmethod
        def neighbors(s):return {(301-s[0],)} if s[0] in (150,151) else set()
        @staticmethod
        def coupling(a,b):return .3 if {a[0],b[0]}=={150,151} else 0.
    result=solve_selected_gvpt2_polyad(Operator(),[(i,) for i in range(300)],2,
        target_energy_cm=150.2,residual_tolerance_cm=1e-8)
    assert result['converged']
    expected=eigh(np.array([[150.,.3],[.3,151.]]),eigvals_only=True)
    np.testing.assert_allclose(result['energies_cm'],expected,atol=1e-10)
