"""Exact Coulomb transition-charge contractions and resumable cache integrity."""
import numpy as np
import pytest
from matrix_pyscf import df_tda


class FittedBlocks:
    def __init__(self,blocks):self.blocks=blocks
    def get_naoaux(self):return len(self.blocks)
    def loop(self,size):
        for start in range(0,len(self.blocks),size):yield self.blocks[start:start+size]


def fixture(monkeypatch):
    rng=np.random.default_rng(625);b=rng.normal(size=(7,5,5));b=(b+b.transpose(0,2,1))/2
    c,_=np.linalg.qr(rng.normal(size=(5,5)));co,cv=c[:,:2],c[:,2:]
    def transform(block,occupied,virtual):
        return np.einsum('pi,Ppq,qa->Pia',occupied,block,virtual).reshape(len(block),-1)
    monkeypatch.setattr(df_tda,'_mo_transition_blocks',transform)
    return rng,b,co,cv


@pytest.mark.parametrize('blocksize',[1,3,7])
def test_exact_coulomb_matches_native_ao_spin_and_complex_batch(monkeypatch,tmp_path,blocksize):
    rng,b,co,cv=fixture(monkeypatch)
    cache=df_tda.DFCoulombTensor(FittedBlocks(b),co,cv,tmp_path,signature={},blocksize=blocksize)
    x=rng.normal(size=(3,2,3))+1j*rng.normal(size=(3,2,3))
    dm=2*np.einsum('pa,xia,qi->xpq',cv,x,co)
    j=np.einsum('Ppq,Prs,xrs->xpq',b,b,dm)
    expected=np.einsum('pa,xpq,qi->xia',cv,j,co).reshape(3,-1)
    np.testing.assert_allclose(cache.apply(x.reshape(3,-1)),expected,rtol=3e-13,atol=3e-13)


def test_coulomb_cache_resumes_and_rejects_corruption(monkeypatch,tmp_path):
    _,b,co,cv=fixture(monkeypatch);transform=df_tda._mo_transition_blocks;calls=[]
    def interrupted(*args):
        calls.append(1)
        if len(calls)==2:raise InterruptedError()
        return transform(*args)
    monkeypatch.setattr(df_tda,'_mo_transition_blocks',interrupted)
    with pytest.raises(InterruptedError):
        df_tda.DFCoulombTensor(FittedBlocks(b),co,cv,tmp_path,signature={},blocksize=3)
    calls=[]
    def resumed(block,*args):calls.append(len(block));return transform(block,*args)
    monkeypatch.setattr(df_tda,'_mo_transition_blocks',resumed)
    cache=df_tda.DFCoulombTensor(FittedBlocks(b),co,cv,tmp_path,signature={},blocksize=3)
    assert calls==[3,1]
    def forbidden(*args):raise AssertionError('Do not retransform completed data')
    monkeypatch.setattr(df_tda,'_mo_transition_blocks',forbidden)
    df_tda.DFCoulombTensor(FittedBlocks(b),co,cv,tmp_path,signature={},blocksize=3)
    corrupt=np.load(cache.directory/'ov.npy',mmap_mode='r+');corrupt[0,0]+=.01;corrupt.flush()
    with pytest.raises(ValueError,match='checksum'):
        df_tda.DFCoulombTensor(FittedBlocks(b),co,cv,tmp_path,signature={},blocksize=3)


def test_native_pyscf_action_with_cached_coulomb_and_exchange_without_scf(monkeypatch,tmp_path):
    pyscf=pytest.importorskip('pyscf')
    from pyscf import gto,dft,lib
    from matrix_pyscf.tda_operator import restricted_tda_operator
    lib.num_threads(1)
    mol=gto.M(atom='H 0 0 0; H 0 0 0.74',basis='sto-3g',verbose=0)
    mf=dft.RKS(mol).density_fit();mf.xc='CAM-B3LYP';mf.grids.level=0
    # A common fixed density is sufficient for an action identity; no SCF job.
    from scipy.linalg import eigh
    _,mf.mo_coeff=eigh(mf.get_hcore(),mf.get_ovlp())
    mf.mo_occ=np.array([2.,0.]);mf.mo_energy=np.array([-.5,.3]);mf.converged=True
    native=restricted_tda_operator(mf)[0]
    monkeypatch.setenv('MATRIX_PYSCF_DF_COULOMB_CACHE','1')
    candidate,_,_,metadata=restricted_tda_operator(mf,df_exchange_cache=tmp_path)
    x=np.array([.7+.3j])
    np.testing.assert_allclose(candidate(x),native(x),rtol=3e-12,atol=3e-12)
    assert metadata['coulomb_cache_bytes']>0
