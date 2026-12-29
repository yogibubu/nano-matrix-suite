"""Direct molecular-orbital GGA quadrature matches native AO contractions."""
import numpy as np
import pytest
from matrix_pyscf.mo_xc import gga_mo_action


def test_gga_mo_action_matches_independent_ao_density_and_potential_contractions():
    rng=np.random.default_rng(625);ao=rng.normal(size=(4,11,5))
    c,_=np.linalg.qr(rng.normal(size=(5,5)));co,cv=c[:,:2],c[:,2:]
    occupied=ao@co;virtual=ao@cv
    kernel=rng.normal(size=(4,4,11));kernel=(kernel+kernel.transpose(1,0,2))/2
    x=rng.normal(size=(3,2,3))+1j*rng.normal(size=(3,2,3))
    expected=[]
    for value in x:
        dm=2*cv@value.T@co.T
        rho=np.einsum('gp,pq,gq->g',ao[0],dm,ao[0])[None]
        gradients=np.asarray([np.einsum('gp,pq,gq->g',ao[k],dm,ao[0])
            +np.einsum('gp,pq,gq->g',ao[0],dm,ao[k]) for k in range(1,4)])
        weights=np.einsum('xyg,yg->xg',kernel,np.vstack((rho,gradients)))
        potential=ao[0].T@(weights[0,:,None]*ao[0])
        for k in range(1,4):
            potential+=ao[k].T@(weights[k,:,None]*ao[0])+ao[0].T@(weights[k,:,None]*ao[k])
        expected.append((co.T@potential@cv).reshape(-1))
    np.testing.assert_allclose(gga_mo_action(occupied,virtual,kernel,x.reshape(3,-1)),
        expected,rtol=4e-13,atol=4e-13)


@pytest.mark.parametrize('xc',['B3LYP','CAM-B3LYP'])
@pytest.mark.parametrize('coulomb',[False,True])
def test_complete_cached_xc_matches_native_pyscf_without_scf(monkeypatch,tmp_path,xc,coulomb):
    pytest.importorskip('pyscf')
    from pyscf import gto,dft,lib
    from scipy.linalg import eigh
    from matrix_pyscf.tda_operator import restricted_tda_operator
    lib.num_threads(1)
    mol=gto.M(atom='H 0 0 0; H 0 0 0.74',basis='sto-3g',verbose=0)
    mf=dft.RKS(mol).density_fit();mf.xc=xc;mf.grids.level=0
    _,mf.mo_coeff=eigh(mf.get_hcore(),mf.get_ovlp())
    mf.mo_occ=np.array([2.,0.]);mf.mo_energy=np.array([-.5,.3]);mf.converged=True
    native=restricted_tda_operator(mf)[0]
    monkeypatch.setenv('MATRIX_PYSCF_MO_XC_CACHE','1')
    monkeypatch.setenv('MATRIX_PYSCF_DF_COULOMB_CACHE',str(int(coulomb)))
    candidate,_,_,metadata=restricted_tda_operator(mf,df_exchange_cache=tmp_path)
    vector=np.array([.7+.3j])
    np.testing.assert_allclose(candidate(vector),native(vector),rtol=4e-12,atol=4e-12)
    batch=np.linspace(-.8,.9,7)[:,None]
    np.testing.assert_allclose(candidate.batch(batch),native.batch(batch),rtol=4e-12,atol=4e-12)
    assert metadata['xc_contraction_backend']=='complete cached MO GGA grid'
    # Completed cache reload preserves all arrays; changed bytes are rejected.
    restored=restricted_tda_operator(mf,df_exchange_cache=tmp_path)[0]
    np.testing.assert_allclose(restored(vector),native(vector),rtol=4e-12,atol=4e-12)
    import json
    status=next(p for p in tmp_path.glob('*/status.json')
                if 'gga_orbital_grid' in p.read_text())
    state=json.loads(status.read_text());name=next(iter(state['blocks'][0]['sha256']))
    values=np.load(status.parent/name,mmap_mode='r+');values.flat[0]+=.01;values.flush()
    with pytest.raises(ValueError,match='checksum'):
        restricted_tda_operator(mf,df_exchange_cache=tmp_path)


def test_orbital_grid_resumes_only_incomplete_blocks(monkeypatch,tmp_path):
    pytest.importorskip('pyscf')
    from pyscf import gto,dft,lib
    from scipy.linalg import eigh
    from matrix_pyscf.mo_xc import GGAOrbitalGridResponse
    lib.num_threads(1)
    mol=gto.M(atom='H 0 0 0; H 0 0 0.74',basis='sto-3g',verbose=0)
    mf=dft.RKS(mol).density_fit();mf.xc='B3LYP';mf.grids.level=0
    _,mf.mo_coeff=eigh(mf.get_hcore(),mf.get_ovlp())
    mf.mo_occ=np.array([2.,0.]);mf.mo_energy=np.array([-.5,.3]);mf.converged=True
    original=mf._numint.block_loop
    def interrupted(*args,**kwargs):
        for i,block in enumerate(original(*args,**kwargs)):
            if kwargs.get('blksize')==56 and i==1:raise InterruptedError()
            yield block
    monkeypatch.setattr(mf._numint,'block_loop',interrupted)
    with pytest.raises(InterruptedError):GGAOrbitalGridResponse(mf,tmp_path,blocksize=56)
    import json,hashlib
    status=next(tmp_path.glob('*/status.json'));state=json.loads(status.read_text())
    assert state['completed_points']==56 and not state['complete']
    name=next(iter(state['blocks'][0]['sha256']));path=status.parent/name
    stamp=path.stat().st_mtime_ns;digest=hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(mf._numint,'block_loop',original)
    cache=GGAOrbitalGridResponse(mf,tmp_path,blocksize=56)
    assert cache.state['complete']
    assert path.stat().st_mtime_ns==stamp
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest


def test_same_sized_grid_blocks_reuse_work_arrays_without_retaining_old_values():
    from matrix_pyscf.mo_xc import _pack_gga_vectors
    rng=np.random.default_rng(625);o=rng.normal(size=(4,11,2));v=rng.normal(size=(4,11,3))
    kernel=rng.normal(size=(4,4,11));x=rng.normal(size=(3,6));work={}
    first=gga_mo_action(o,v,kernel,x,packed=_pack_gga_vectors(x,2,3),work=work).copy()
    ids={name:id(value) for name,value in work.items() if isinstance(value,np.ndarray)}
    second=gga_mo_action(o,v,kernel,2*x,packed=_pack_gga_vectors(2*x,2,3),work=work)
    assert ids=={name:id(value) for name,value in work.items() if isinstance(value,np.ndarray)}
    np.testing.assert_allclose(second,2*first,rtol=3e-13,atol=3e-13)


def test_parallel_grid_blocks_match_complete_grid_and_preserve_saved_bytes(tmp_path,monkeypatch):
    from pyscf import lib
    from matrix_pyscf.mo_xc import GGAOrbitalGridResponse
    import hashlib
    rng=np.random.default_rng(625);o=rng.normal(size=(4,113,2));v=rng.normal(size=(4,113,3))
    kernel=rng.normal(size=(4,4,113));x=rng.normal(size=(7,6))+1j*rng.normal(size=(7,6))
    cache=object.__new__(GGAOrbitalGridResponse)
    cache.no=2;cache.nv=3;cache.n=6;cache.directory=tmp_path;cache.state={'blocks':[]}
    for start in range(0,113,11):
        stop=min(113,start+11);cache.state['blocks'].append({'start':start})
        for name,value in [('occ',o[:,start:stop]),
                           ('vir',v[:,start:stop]),('kernel',kernel[:,:,start:stop])]:
            np.save(tmp_path/f'{name}-{start}.npy',value)
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.glob('*.npy')}
    prior=lib.num_threads();lib.num_threads(3)
    try:
        monkeypatch.setenv('MATRIX_PYSCF_GGA_GRID_CONTRACTION','serial')
        reference=cache.apply(x)
        monkeypatch.setenv('MATRIX_PYSCF_GGA_GRID_CONTRACTION','parallel')
        actual=cache.apply(x)
        np.testing.assert_allclose(actual,reference,rtol=4e-12,atol=4e-12)
        np.testing.assert_allclose(actual,gga_mo_action(o,v,kernel,x),rtol=4e-12,atol=4e-12)
        np.testing.assert_allclose(cache.apply(2*x),2*actual,rtol=4e-12,atol=4e-12)
    finally:lib.num_threads(prior)
    assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.glob('*.npy')}
