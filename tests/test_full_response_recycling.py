"""Full non-Hermitian X/Y recycling against independent dense equations."""
import numpy as np
import pytest
from scipy.linalg import lstsq
from matrix_numerics.sternheimer import (
    RecycledShiftedResponse,least_residual_diagonal_inverse,shifted_product_projection,
)


def reference():
    rng=np.random.default_rng(832)
    a=rng.normal(size=(12,12));a=(a+a.T)*.002+np.diag(np.linspace(.08,.5,12))
    b=rng.normal(size=(12,12));b=(b+b.T)*.001
    return rng,np.block([[a,b],[-b,-a]])


def test_nonhermitian_two_level_inverse_retains_exact_shifted_secants():
    rng,a=reference();u=rng.normal(size=(24,6))+1j*rng.normal(size=(24,6));shift=-.19-.0037j
    m=least_residual_diagonal_inverse(np.diag(a),u,a@u,shift=shift)
    actual=np.column_stack([m@v for v in ((a+shift*np.eye(24))@u).T])
    np.testing.assert_allclose(actual,u,atol=2e-12,rtol=2e-12)


def test_compressed_multifrequency_residual_matches_full_original_equation():
    rng,a=reference();v=rng.normal(size=(9,24));av=v@a.T;rhs=rng.normal(size=24)
    shifts=np.array([-.08-.0037j,-.2-.0037j,-.4-.0037j])
    q,aq,c,res=shifted_product_projection(v,av,rhs,shifts)
    np.testing.assert_allclose(aq,a@q,rtol=1e-12,atol=1e-12)
    for k,z in enumerate(shifts):
        x=q@c[:,k];expected=lstsq((av+z*v).T,rhs,lapack_driver='gelsy')[0]@v
        np.testing.assert_allclose(x,expected,rtol=1e-11,atol=1e-11)
        assert res[k]==pytest.approx(np.linalg.norm(a@x+z*x-rhs)/np.linalg.norm(rhs),rel=1e-12)


def test_full_casida_recycling_matches_dense_solutions_and_retains_native_bytes():
    rng,a=reference();v=np.eye(24)[:5];observed=[]
    def action(x):
        p=a@x;observed.append((x.copy(),p.copy()));return p
    solver=RecycledShiftedResponse(action,np.diag(a),target=.2,space=8,restart=18,
        max_cycles=10,initial_vectors=v,initial_products=v@a.T,hermitian=False,
        preconditioner_strategy='least_residual',archive_capacity=30)
    rhs=rng.normal(size=24)
    for shift in (-.12-.0037j,-.3-.0037j):
        x,status,ax,details=solver.solve(rhs,shift=shift,tolerance=1e-10)
        assert status==0
        assert details['true_relative_residual']<1e-10
        np.testing.assert_allclose(x,np.linalg.solve(a+shift*np.eye(24),rhs),rtol=1e-8,atol=1e-8)
        np.testing.assert_allclose(ax,a@x,rtol=1e-12,atol=1e-12)
    for x,p in zip(solver.archive_vectors,solver.archive_products,strict=True):
        assert (any(np.array_equal(x,xx) and np.array_equal(p,pp) for xx,pp in observed) or
                any(np.array_equal(x,xx) and np.array_equal(p,pp) for xx,pp in zip(v,v@a.T)))


def test_nonhermitian_cannot_accidentally_use_positive_hermitian_preconditioner():
    _,a=reference()
    with pytest.raises(ValueError,match='Non-Hermitian'):
        RecycledShiftedResponse(lambda x:a@x,np.diag(a),target=.2,hermitian=False)


def test_restored_response_inverse_reduces_products_without_changing_equation(tmp_path,record_property):
    from matrix_gfn2.optical_response import FullOpticalResponseModel
    rng,a=reference();n=len(a)//2
    model=FullOpticalResponseModel(a[:n,:n],a[:n,n:],rng.normal(size=(n,3)))
    model.save_checkpoint(tmp_path)
    restored=FullOpticalResponseModel(model.a_hartree,model.b_hartree,model.dipole_vertices_au)
    restored.restore_checkpoint(tmp_path)
    shift=-.19-.0037j;rhs=rng.normal(size=2*n)
    inverse=restored.shifted_inverse(shift)
    np.testing.assert_allclose(inverse@rhs,np.linalg.solve(a+shift*np.eye(2*n),rhs),rtol=1e-11,atol=1e-11)
    # A saved smaller model need not be exactly the final operator.
    actual=a+np.diag(rng.normal(size=2*n)*1e-5)
    results=[]
    for factory in (None,restored.shifted_inverse):
        solver=RecycledShiftedResponse(lambda x:actual@x,np.diag(actual),target=.19,
            space=4,restart=24,max_cycles=3,hermitian=False,
            preconditioner_strategy='least_residual',inverse_factory=factory)
        x,status,_,details=solver.solve(rhs,shift=shift,tolerance=1e-9)
        assert status==0
        assert np.linalg.norm(actual@x+shift*x-rhs)/np.linalg.norm(rhs)<1e-9
        results.append(details['matrix_products'])
    assert results[1]<results[0]/2
    record_property('diagonal_preconditioner_products',results[0])
    record_property('retained_inverse_preconditioner_products',results[1])
    u=rng.normal(size=(2*n,4))
    m=least_residual_diagonal_inverse(np.diag(actual),u,actual@u,shift=shift,base_inverse=inverse)
    np.testing.assert_allclose(np.column_stack([m@v for v in ((actual+shift*np.eye(2*n))@u).T]),u,atol=2e-11)


def test_factorized_orbital_gauge_mapping_matches_explicit_transition_embedding():
    from matrix_gfn2.response_embedding import factorized_transition_projection
    rng=np.random.default_rng(998)
    so=np.linalg.qr(rng.normal(size=(4,4)))[0]
    sv=np.linalg.qr(rng.normal(size=(5,5)))[0]
    i,j=np.indices((4,5)).reshape(2,-1);lo,lv=i[:7],j[:7]
    mapping=factorized_transition_projection(so,sv,i,j,lo,lv)
    explicit=so[i[:,None],lo]*sv[j[:,None],lv]
    x=rng.normal(size=7)+1j*rng.normal(size=7)
    np.testing.assert_allclose(mapping@x,explicit@x,atol=1e-14)
    np.testing.assert_allclose(mapping.rmatvec(mapping@x),x,atol=1e-14)
    with pytest.raises(ValueError,match='leave'):
        factorized_transition_projection(so,sv,i[:10],j[:10],lo,lv)
