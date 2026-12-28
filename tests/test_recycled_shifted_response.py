"""Original-operator checks for laser-targeted, cross-branch response reuse."""
import inspect

import numpy as np
import pytest
from scipy.sparse.linalg import LinearOperator, gmres

from matrix_numerics.sternheimer import (
    RecycledShiftedResponse, restored_gmres_products, spectral_diagonal_inverse,
    block_bfgs_diagonal_inverse,
)


def reference():
    rng=np.random.default_rng(413)
    u,_=np.linalg.qr(rng.normal(size=(28,28)))
    energies=np.r_[np.linspace(.082,.096,9),np.linspace(.15,1.2,19)]
    return rng,(u*energies)@u.T,energies,u


@pytest.mark.parametrize('shift',[-.0885-.0037j,.0885+.0037j])
def test_block_bfgs_inverse_matches_dense_shifted_positive_secant_model(shift):
    rng,a,_,_=reference()
    u,_=np.linalg.qr(rng.normal(size=(28,5))+1j*rng.normal(size=(28,5)))
    au=a@u;d=np.diag(a);du=d[:,None]*u
    model=np.diag(d)-du@np.linalg.solve(u.conj().T@du,du.conj().T)
    model+=au@np.linalg.solve(u.conj().T@au,au.conj().T)
    assert np.min(np.linalg.eigvalsh(model))>0
    np.testing.assert_allclose(model@u,au,rtol=3e-13,atol=3e-13)
    inverse=block_bfgs_diagonal_inverse(d,u,au,shift=shift)
    y=rng.normal(size=28)+1j*rng.normal(size=28)
    expected=np.linalg.solve(model+shift*np.eye(28),y)
    np.testing.assert_allclose(inverse@y,expected,rtol=3e-11,atol=3e-11)
    np.testing.assert_allclose(np.column_stack([inverse@v for v in (au+shift*u).T]),
                               u,rtol=3e-11,atol=3e-11)


def test_unusable_bfgs_seed_falls_back_without_changing_the_original_equation():
    rng,a,e,u=reference();diagonal=np.diag(a).copy();diagonal[0]=0
    b=rng.normal(size=28);shift=-.0885-.0037j
    model=RecycledShiftedResponse(lambda x:a@x,diagonal,target=.0885,space=12,restart=20,
        initial_vectors=u[:,:9].T,initial_products=(a@u[:,:9]).T)
    x,status,ax,details=model.solve(b,shift=shift,tolerance=1e-10)
    assert status==0 and details['preconditioner_fallbacks']>0
    np.testing.assert_allclose(x,np.linalg.solve(a+shift*np.eye(28),b),rtol=2e-9,atol=2e-9)
    assert np.linalg.norm(ax+shift*x-b)/np.linalg.norm(b)<1e-10


def test_durable_archive_preserves_actual_operator_bytes_instead_of_transformed_images():
    rng,a,_,_=reference();observed=[]
    def action(x):
        value=a@x;observed.append((np.array(x,copy=True),value.copy()));return value
    model=RecycledShiftedResponse(action,np.diag(a),target=.0885,space=12,restart=20)
    model.solve(rng.normal(size=28),shift=-.0885-.0037j,tolerance=1e-10)
    assert model.archive_vectors
    for x,ax in zip(model.archive_vectors,model.archive_products,strict=True):
        assert any(np.array_equal(x,old_x) and np.array_equal(ax,old_ax)
                   for old_x,old_ax in observed)


def test_nearly_dependent_saved_images_reduce_only_the_recycle_space():
    rng,a,_,_=reference()
    v=np.eye(28)[:8].copy();v[7]=v[0]+1e-7*v[7]
    products=(a@v.T).T
    products[7,6]+=2e-13
    model=RecycledShiftedResponse(lambda x:a@x,np.diag(a),target=.0885,
        initial_vectors=v,initial_products=products,space=8,restart=20)
    rhs=rng.normal(size=28);shift=.0885+.0037j
    x,status,ax,details=model.solve(rhs,shift=shift,tolerance=1e-10)
    assert status==0 and details['dependent_recycle_directions']>0
    assert np.linalg.norm(ax+shift*x-rhs)/np.linalg.norm(rhs)<1e-10
    assert x.shape==(28,)


def test_finite_precision_coarse_images_do_not_set_the_original_residual_floor():
    rng,a,e,u=reference();b=rng.normal(size=28);shift=-.0885-.0037j
    # Hermitian coarse data can still have a small action error. The accepted
    # result must solve A, not the slightly perturbed coarse recurrence.
    model=RecycledShiftedResponse(lambda x:a@x,np.diag(a),target=.0885,space=12,restart=20,
        initial_vectors=u.T,initial_products=(a@u+1e-12*u).T)
    x,status,ax,details=model.solve(b,shift=shift,tolerance=1e-12)
    assert status==0 and details['gmres_polishing']
    assert details['reliable_updates']>=2
    assert np.linalg.norm(ax+shift*x-b)/np.linalg.norm(b)<1e-12
    np.testing.assert_allclose(x,np.linalg.solve(a+shift*np.eye(28),b),rtol=1e-10,atol=1e-10)


@pytest.mark.parametrize('rank',[0,3])
def test_spectral_inverse_roundtrip_on_complex_vectors(rank):
    rng,a,e,u=reference()
    m=spectral_diagonal_inverse(np.diag(a),e[:rank],u[:,:rank],shift=-.0885-.0037j)
    x=rng.normal(size=28)+1j*rng.normal(size=28)
    np.testing.assert_allclose(m.inverse_action(m@x),x,rtol=2e-12,atol=2e-12)
    np.testing.assert_allclose(m@m.inverse_action(x),x,rtol=2e-12,atol=2e-12)


def test_restore_images_from_the_actual_scipy_gmres_rotations():
    rng,a,e,u=reference();shift=-.0885-.0037j
    m=spectral_diagonal_inverse(np.diag(a),e[:3],u[:,:3],shift=shift)
    saved=[]
    def apply(x):
        frame=inspect.currentframe().f_back
        while frame is not None:
            if frame.f_code.co_name=='gmres' and frame.f_locals.get('col')==3 and not saved:
                d=frame.f_locals
                saved.append((d['v'][:4].copy(),d['h'][:3,:4].copy(),d['givens'][:3].copy()))
                break
            frame=frame.f_back
        return a@x+shift*x
    gmres(LinearOperator(a.shape,matvec=apply,dtype=complex),rng.normal(size=28).astype(complex),
          M=m,restart=8,maxiter=1,rtol=1e-12)
    assert len(saved)==1
    v,h,g=saved[0]
    actual=restored_gmres_products(v,h,g,m.inverse_action,shift)
    np.testing.assert_allclose(actual,(a@v[:3].T).T,rtol=1e-10,atol=1e-11)


def test_all_six_systems_recycle_unshifted_images_and_match_direct_solutions():
    rng,a,e,u=reference();dipoles=rng.normal(size=(3,28));z=.0885+.0037j
    model=RecycledShiftedResponse(lambda x:a@x,np.diag(a),target=z.real,
        space=12,restart=20,initial_vectors=u[:,:9].T,
        initial_products=(a@u[:,:9]).T)
    for branch in (-1,1):
        for axis,b in enumerate(dipoles):
            x,status,ax,details=model.solve(b,shift=branch*z,tolerance=1e-10)
            assert status==0
            np.testing.assert_allclose(x,np.linalg.solve(a+branch*z*np.eye(28),b),
                                       rtol=2e-9,atol=2e-9)
            np.testing.assert_allclose(ax,a@x,rtol=2e-10,atol=2e-10)
            assert np.linalg.norm(ax+branch*z*x-b)/np.linalg.norm(b)<1e-10
            if branch==1 or axis:assert details['recycled_vectors']>0
            for vector,product in model.recycled:
                np.testing.assert_allclose(product,a@vector,rtol=2e-9,atol=2e-9)
            assert len(model.archive_vectors)<=model.archive_capacity
            for vector,product in zip(model.archive_vectors,model.archive_products,strict=True):
                np.testing.assert_allclose(product,a@vector,rtol=2e-9,atol=2e-9)
    assert min(abs(np.array(model.last_ritz_energies)-z.real))<.005


def test_restored_operator_pairs_are_checked_for_hermiticity():
    _,a,_,_=reference();v=np.eye(28)[:3];products=(a@v.T).T
    products[0,1]+=.1
    model=RecycledShiftedResponse(lambda x:a@x,np.diag(a),target=.0885,
        initial_vectors=v,initial_products=products)
    with pytest.raises(RuntimeError,match='Hermitian'):
        model.solve(np.ones(28),shift=-.0885-.0037j)


def test_pyscf_provider_checks_every_recycled_component_with_native_action(monkeypatch):
    from matrix_pyscf import tda_operator
    from matrix_pyscf.damped_response import PySCFIterativePolarizability
    rng,a,e,u=reference();dipoles=rng.normal(size=(3,28));checked=[];saved=[]
    def apply(x):return a@x
    def original(x):checked.append(np.array(x,copy=True));return a@x
    apply.reference_apply=original
    monkeypatch.setattr(tda_operator,'restricted_tda_operator',
        lambda mf,**kw:(apply,np.diag(a),dipoles,{}))
    provider=PySCFIterativePolarizability(object(),tolerance=1e-10,recycle_space=12,
        initial_krylov_vectors=u[:,:9].T,initial_krylov_products=(a@u[:,:9]).T,
        component_callback=saved.append)
    actual=provider.tensor(laser_nm=514.5,damping_hartree=.0037)
    z=45.5633525/514.5+.0037j
    expected=2*sum(dipoles@np.linalg.solve(a+s*z*np.eye(28),dipoles.T) for s in (-1,1))
    np.testing.assert_allclose(actual,expected,rtol=2e-9,atol=2e-9)
    assert len(checked)==len(saved)==len(provider.diagnostics)==6
    assert all(x['relative_residual']<1e-10 for x in provider.diagnostics)
    assert saved[-1]['response_vectors'].shape==(2,3,28)
    assert all(x['solver'].startswith('scipy GCROT') for x in provider.diagnostics)


def test_recycling_reduces_operator_products_at_the_same_tolerance(monkeypatch):
    from matrix_pyscf import tda_operator
    from matrix_pyscf.damped_response import PySCFIterativePolarizability
    rng,a,_,_=reference();dipoles=rng.normal(size=(3,28));counts={};tensors=[]
    for space in (0,12):
        calls=[]
        def action(x):calls.append(1);return a@x
        monkeypatch.setattr(tda_operator,'restricted_tda_operator',
            lambda mf,**kw:(action,np.diag(a),dipoles,{}))
        provider=PySCFIterativePolarizability(object(),tolerance=1e-10,
            restart=20,recycle_space=space)
        tensors.append(provider.tensor(laser_nm=514.5,damping_hartree=.0037))
        counts[space]=len(calls)
        assert max(d['relative_residual'] for d in provider.diagnostics)<1e-10
    np.testing.assert_allclose(tensors[1],tensors[0],rtol=2e-9,atol=2e-9)
    assert counts[12]<counts[0]


def test_native_qualified_components_resume_without_repeating_their_solves(monkeypatch):
    from matrix_pyscf import tda_operator
    from matrix_pyscf.damped_response import PySCFIterativePolarizability,QualifiedResponseComponents
    rng,a,_,_=reference();dipoles=rng.normal(size=(3,28));checked=[]
    def apply(x):return a@x
    def original(x):checked.append(1);return a@x
    apply.reference_apply=original
    monkeypatch.setattr(tda_operator,'restricted_tda_operator',lambda *args,**kw:(apply,np.diag(a),dipoles,{}))
    monkeypatch.setattr(tda_operator,'_reference_signature',lambda mf:'same-frozen-H')
    mf=object();old=PySCFIterativePolarizability(mf,tolerance=1e-10,recycle_space=12)
    expected=old.tensor(laser_nm=514.5,damping_hartree=.0037)
    certificate=QualifiedResponseComponents('same-frozen-H',(0.,0.,0.),514.5,.0037,
        old.response_vectors,tuple(old.diagnostics[:2]))
    checked.clear()
    new=PySCFIterativePolarizability(mf,tolerance=1e-10,recycle_space=12,
        qualified_components=certificate)
    actual=new.tensor(laser_nm=514.5,damping_hartree=.0037)
    np.testing.assert_allclose(actual,expected,rtol=2e-9,atol=2e-9)
    assert len(checked)==4
    assert all(x['reused_qualified_component'] and x['matrix_products']==0 for x in new.diagnostics[:2])
    with pytest.raises(ValueError,match='wavelength'):
        new.tensor(laser_nm=355.,damping_hartree=.0037)
    monkeypatch.setattr(tda_operator,'_reference_signature',lambda mf:'changed-H')
    with pytest.raises(ValueError,match='another electronic'):
        PySCFIterativePolarizability(mf,qualified_components=certificate)
