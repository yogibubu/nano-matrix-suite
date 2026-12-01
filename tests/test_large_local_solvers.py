"""Residual and parity tests for the formerly stalled local solvers."""
from types import SimpleNamespace
import numpy as np
import pytest


def chain(tmp_path, n, shuffled=False):
    t = np.arange(n,dtype=float)
    xyz = np.column_stack((1.5*t,.35*np.sin(1.3*t),.25*np.cos(.7*t)))
    if shuffled:
        xyz = xyz[np.random.default_rng(52).permutation(n)]
    path = tmp_path/'chain.xyz'
    path.write_text(str(n)+'\nSolver test\n'+''.join(f'C {x:.12f} {y:.12f} {z:.12f}\n' for x,y,z in xyz))
    return path,xyz


@pytest.mark.parametrize('n,shuffled', [(64,False),(64,True),(256,False)])
def test_large_primitive_inverse_residual_and_bounded_storage(tmp_path,n,shuffled,monkeypatch):
    from matrix_link.sycart_matrix_free import build_matrix_free_sycart_runtime
    from matrix_smith.sparse_simple_chart import SparseSimpleChart
    from scipy.sparse import csr_matrix
    def forbidden(*args,**kwargs):
        raise AssertionError('dense sparse-matrix conversion')
    monkeypatch.setattr(csr_matrix,'toarray',forbidden)
    path,xyz = chain(tmp_path,n,shuffled)
    projector = build_matrix_free_sycart_runtime(SimpleNamespace(point_group='C1',operations=()),xyz)
    chart = SparseSimpleChart(path,projector,pair_error_tolerance=1.e-4)
    g = projector.project(np.random.default_rng(17).normal(size=xyz.size))
    internal = chart.adjoint(g,xyz)
    residual = np.linalg.norm(chart.pullback(internal,xyz)-g)/np.linalg.norm(g)
    assert residual < 1.e-7
    assert chart.last_inverse_audit['iterations'] <= 128
    assert chart.last_inverse_audit['factor_nnz'] <= 8*chart.last_inverse_audit['gram_nnz']
    assert chart.oracle_hessian.audit['shift_invert_maximum_relative_residual'] < 1.e-8


def test_sparse_redundant_preconditioned_backtransform_roundtrip(tmp_path, monkeypatch):
    from matrix_link.sycart_matrix_free import build_matrix_free_sycart_runtime
    from matrix_smith.sparse_simple_chart import SparseSimpleChart

    monkeypatch.setenv('MATRIX_COORDINATE_THREADS', '4')
    path, xyz = chain(tmp_path, 16)
    projector = build_matrix_free_sycart_runtime(
        SimpleNamespace(point_group='C1', operations=()), xyz
    )
    chart = SparseSimpleChart(path, projector, pair_error_tolerance=1.e-4)
    displacement = projector.project(
        2.e-3*np.random.default_rng(43).normal(size=xyz.size)
    ).reshape(xyz.shape)
    target_xyz = chart.reference+displacement
    target_q = chart.actual_q(target_xyz)
    realized, audit = chart.realize(target_q, chart.reference)

    np.testing.assert_allclose(realized, target_xyz, atol=1.e-7)
    assert audit['method'] == 'SPARSE_REDUNDANT_PRECONDITIONED_GAUSS_NEWTON'
    assert audit['normal_residual'] <= 1.e-7
    assert audit['linear_solves'] <= audit['iterations']


def test_shift_invert_conditioning_matches_dense_projected_reference(tmp_path):
    from matrix_oracle import build_initial_hessian
    from matrix_chem.structural_corrections import BOHR_TO_ANGSTROM
    path,xyz = chain(tmp_path,40)
    source = build_initial_hessian(path,pair_error_tolerance=1.e-4)
    _,_,vt = np.linalg.svd(source.external_rows,full_matrices=True)
    tangent = vt[len(source.external_rows):].T
    raw = source.raw.dense(tangent)*BOHR_TO_ANGSTROM**2
    values,vectors = np.linalg.eigh(raw)
    shift = max(.01-values[0],0.)
    expected = (vectors*np.minimum(values+shift,5.))@vectors.T
    actual = np.column_stack([tangent.T@source.cartesian_action(v) for v in tangent.T])*BOHR_TO_ANGSTROM**2
    assert source.shift == pytest.approx(shift,abs=1.e-8)
    np.testing.assert_allclose(actual,expected,atol=1.e-8)


def test_sparse_solver_does_not_accept_budget_exhaustion_or_inconsistent_rhs():
    from matrix_chem.sparse_krylov import checked_gmres
    diagonal = np.linspace(1.,100.,200)
    with pytest.raises(RuntimeError,match='sparse solve failed'):
        checked_gmres(lambda v:diagonal*v,np.ones(200),lambda v:v,maximum_iterations=1)
    with pytest.raises(RuntimeError,match='sparse solve failed'):
        checked_gmres(lambda v:np.zeros_like(v),np.ones(20),lambda v:v,maximum_iterations=2)


def test_sparse_rectangular_preconditioner_has_exact_transpose():
    from scipy.sparse import diags
    from matrix_chem.sparse_krylov import SparseKrylovPreconditioner
    matrix = diags([-np.ones(19),3*np.ones(20),-np.ones(19)],[-1,0,1])
    inverse = SparseKrylovPreconditioner(matrix,diagonal_shift=1.e-10)
    rng = np.random.default_rng(1)
    u,v = rng.normal(size=(2,20))
    assert inverse.right(u)@v == pytest.approx(u@inverse.right_transpose(v),abs=1.e-12)
    assert inverse.nnz <= inverse.storage_limit
