import numpy as np
import pytest
from scipy.sparse import bmat,csc_matrix
from scipy.sparse.linalg import spsolve
from matrix_kinetics.master_equation import StateMeasure,MasterEquationBuilder,ConstrainedSourceSolver


def model():
    blocks=[StateMeasure(name,[50,150,250],[100]*3,np.log([1,2,3]),'zero',('SAM',)) for name in ('A','B')]
    b=MasterEquationBuilder(blocks,300)
    b.add_sink('A','P',[.1,.3,.5]);b.add_sink('B','P',[.3,.5,.7])
    b.add_isomerization('A','B',np.arange(3),np.arange(3),[1e-10]*3)
    return b.build()


def test_batched_reusable_factor_matches_independent_saddle_system():
    eq=model();solver=ConstrainedSourceSolver(eq)
    source=np.arange(1,13,dtype=float).reshape(6,2)
    actual=solver.solve(source,return_responses=True)
    R=np.array([[1,1,1,0,0,0],[0,0,0,1,1,1]],float)
    E=np.zeros((6,2))
    for i,block in enumerate(eq.blocks):
        p=np.exp(block.thermal_log_weights(300));E[i*3:i*3+3,i]=p/p.sum()
    K=bmat([[eq.generator,csc_matrix(E)],[csc_matrix(R),None]],format='csc')
    expected=np.column_stack([spsolve(K,np.r_[-v,0,0])[:6] for v in source.T])
    np.testing.assert_allclose(actual.responses,expected,atol=1e-12)
    np.testing.assert_allclose(actual.well_fluxes,R@(source+eq.generator@expected),atol=1e-12)
    assert np.max(actual.relative_residuals)<1e-12
    # A reused factor must remain accurate across sources of different units.
    scaled=solver.solve(source*np.array([1e-30,1e20]),return_responses=True)
    np.testing.assert_allclose(scaled.responses,actual.responses*np.array([1e-30,1e20]),rtol=1e-12,atol=0)


def test_sparse_constraints_and_validation():
    solver=ConstrainedSourceSolver(model())
    assert solver.embedding.nnz==solver.size
    assert solver.solve(np.ones(6)).responses is None
    for invalid in (np.zeros(6),-np.ones(6),np.ones(5),np.full(6,np.nan)):
        with pytest.raises(ValueError):solver.solve(invalid)


def test_pressure_scan_reuses_data_and_validates_sparse_pattern():
    from scipy.sparse import coo_matrix
    from matrix_kinetics.master_equation.pressure_scan import PreparedPressureScan
    eq=model()
    # Reversible intrawell collisions on two equal-energy catalogues.
    pi=np.exp(eq.blocks[0].thermal_log_weights(300));pi/=pi.sum()
    bath=np.zeros((6,6))
    for start in (0,3):
        for i in range(3):
            for j in range(i):
                bath[start+i,start+j]=pi[i]
                bath[start+j,start+i]=pi[j]
    bath-=np.diag(bath.sum(axis=0))
    scan=PreparedPressureScan(eq,coo_matrix(bath))
    source=np.arange(1,7,dtype=float)
    for pressure in (.001,1.,10.):
        actual=scan.solver(pressure,reuse_ordering=True).solve(source,return_responses=True)
        expected=ConstrainedSourceSolver(scan.equation(pressure)).solve(source,return_responses=True)
        np.testing.assert_allclose(actual.responses,expected.responses,atol=1e-11)
        assert scan.equation(pressure).blocks is eq.blocks
    assert scan.ordering_cache.hits==2 and scan.ordering_cache.misses==1
    with pytest.raises(ValueError):scan.equation(-1)
    from matrix_kinetics.master_equation.pressure_scan import SparseOrderingCache
    from scipy.sparse import eye
    with pytest.raises(ValueError):PreparedPressureScan(eq,eye(6,format='csc'))
    cache=SparseOrderingCache()
    ConstrainedSourceSolver(eq,ordering_cache=cache)
    assert cache.get(eye(9,format='csc')) is None
