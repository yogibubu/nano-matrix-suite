"""Preserved complex Krylov state is an initial guess, never a final response."""
import importlib.util
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('checkpoint_response',
    Path(__file__).parents[1]/'tools/benchmarks/checkpoint_pyscf_response.py')
checkpoint=importlib.util.module_from_spec(spec);spec.loader.exec_module(checkpoint)


def test_current_complex_gmres_cycle_uses_the_native_triangular_convention():
    rng=np.random.default_rng(625)
    q,_=np.linalg.qr(rng.normal(size=(11,4))+1j*rng.normal(size=(11,4)))
    basis=q.T
    upper=np.triu(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)))+3*np.eye(4)
    coefficients=rng.normal(size=4)+1j*rng.normal(size=4)
    x=rng.normal(size=11)+1j*rng.normal(size=11)
    h=np.zeros((4,5),complex);h[:,:4]=upper.T
    rhs=np.r_[upper@coefficients,0j]
    actual=checkpoint.recover_iterate(x,basis,h,rhs)
    np.testing.assert_allclose(actual,x+coefficients@basis,rtol=1e-13,atol=1e-13)


def test_singular_cycle_is_not_shifted_or_filled():
    with pytest.raises(RuntimeError,match='singular'):
        checkpoint.recover_iterate(np.zeros(4),np.eye(4)[:2],np.zeros((2,3)),np.ones(3))


def test_current_gcrot_cycle_restores_native_update_and_all_original_products():
    import inspect
    from scipy.sparse.linalg import LinearOperator,gcrotmk
    from scipy.linalg import qr,solve_triangular
    rng=np.random.default_rng(726)
    a=rng.normal(size=(25,25))+1j*rng.normal(size=(25,25))
    a=(a+a.conj().T)/2+5*np.eye(25);shift=-3+.03j
    rhs=rng.normal(size=25)+1j*rng.normal(size=25)
    u,_=qr(rng.normal(size=(25,3)),mode='economic')
    c,r=qr((a+shift*np.eye(25))@u,mode='economic')
    u=solve_triangular(r.T,u.T,lower=True).T
    captured={}
    class Preserved(RuntimeError):pass
    def action(x):
        frame=inspect.currentframe().f_back
        while frame and frame.f_code.co_name!='_fgmres':frame=frame.f_back
        if frame and frame.f_locals['j']==5:
            f=frame.f_locals;outer=frame.f_back.f_locals
            captured.update(x=outer['x'].copy(),z=np.array(f['zs']),v=np.array(f['vs']),
                q=f['Q'].copy(),r=f['R'].copy(),b=f['B'].copy(),
                c=np.array([p[0] for p in outer['CU']]),
                u=np.array([p[1] for p in outer['CU']]),beta=outer['beta'],shift=shift)
            raise Preserved()
        return (a+shift*np.eye(25))@x
    with pytest.raises(Preserved):
        gcrotmk(LinearOperator((25,25),matvec=action,dtype=complex),rhs,
                CU=[(ci.copy(),ui.copy()) for ci,ui in zip(c.T,u.T)],m=10,k=3,
                rtol=1e-12,atol=0.)
    recovered,vectors,products=checkpoint.recover_gcrot_cycle(**captured)
    np.testing.assert_allclose(products,vectors@a.T,rtol=3e-13,atol=3e-13)
    predicted=captured['beta']*abs(captured['q'][0,-1])
    np.testing.assert_allclose(np.linalg.norm((a+shift*np.eye(25))@recovered-rhs),
                               predicted,rtol=3e-13,atol=3e-13)
    assert predicted<np.linalg.norm((a+shift*np.eye(25))@captured['x']-rhs)
    # Transformed C/U pairs need not preserve an original A product to the
    # required accuracy. Keep the separately retained original action bytes.
    trusted=captured['u'].copy();trusted_products=trusted@a.T
    changed=dict(captured);changed['u']=trusted+1e-6
    _,raw_vectors,raw_products=checkpoint.recover_gcrot_cycle(**changed,
        original_pairs=(trusted,trusted_products))
    np.testing.assert_allclose(raw_products,raw_vectors@a.T,rtol=3e-13,atol=3e-13)


def test_native_tda_checkpoint_retains_the_complete_computed_prefix(monkeypatch,tmp_path):
    import h5py
    point=tmp_path/'complex/Au/12-minus';point.mkdir(parents=True)
    values=dict(mo_coeff=np.eye(4),mo_occ=np.array([2.,2.,0.,0.]),
                mo_energy=np.array([-.3,-.2,.1,.2]),e_tot=np.asarray(-1.))
    with h5py.File(point/'scf.chk','w') as archive:
        for key,value in values.items():archive['scf/'+key]=value
    hashes={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
            for k,v in values.items()}
    (point/'scf-qualified.json').write_text(json.dumps(dict(scf_array_sha256=hashes)))
    (point/'geometry.json').write_text('{}')
    (tmp_path/'reference.json').write_text(json.dumps(dict(laser_nm=514.5,damping_hartree=.0037)))
    vectors=np.eye(4);products=np.diag([.2,.3,.4,.5])
    monkeypatch.setattr(checkpoint,'read_array',lambda pid,ptr: vectors if ptr==1 else products)
    report='    eigh (pyscf/tdscf/_lr_eig.py:100)\n        xs: <numpy.ndarray at 0x1>\n        ax: <numpy.ndarray at 0x2>\n    TDA.kernel (pyscf/tdscf/rhf.py:100)\n'
    output=point/'preserved'
    record=checkpoint.preserve_native_prefix(123,point,output,report)
    assert record['source_columns']==4
    assert record['completed_components']==0 and not record['accepted_response']
    assert record['operator_pairs_require_action_check']
    with np.load(output/'operator-pairs.npz') as data:
        np.testing.assert_array_equal(data['vectors'],vectors)
        np.testing.assert_array_equal(data['products'],products)
