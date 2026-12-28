"""Algebra and cache integrity of complete-space fitted TDA exchange."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from matrix_pyscf import df_tda


class FittedBlocks:
    def __init__(self, blocks):
        self.blocks = blocks
    def get_naoaux(self):
        return len(self.blocks)
    def loop(self, size):
        for start in range(0, len(self.blocks), size):
            yield self.blocks[start:start+size]


@pytest.mark.parametrize('native_layers,prepared,parallel', [
    (['disabled'], False, True), (['disabled'], True, False),
    (['pthreads'], False, False), (['disabled', 'pthreads'], False, False),
    ([], False, False),
])
def test_metric_preparation_avoids_nested_native_blas(monkeypatch, native_layers, prepared, parallel):
    pytest.importorskip('pyscf')
    import threadpoolctl
    from contextlib import contextmanager
    entered = []
    class Controller:
        def info(self):
            return [dict(user_api='blas', filepath='/site/pyscf/lib/libblas.so',
                         threading_layer=layer) for layer in native_layers]
        @contextmanager
        def limit(self, **kwargs):
            entered.append(kwargs)
            yield
    monkeypatch.setattr(threadpoolctl, 'ThreadpoolController', Controller)
    fitting = SimpleNamespace(_cderi='prepared' if prepared else None,
                              get_naoaux=lambda: 7)
    assert df_tda._auxiliary_size(fitting) == 7
    assert bool(entered) == parallel


def data(monkeypatch):
    rng = np.random.default_rng(625)
    tensor = rng.normal(size=(7, 5, 5))
    tensor = (tensor + tensor.transpose(0, 2, 1)) / 2
    c, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    co, cv = c[:, :2], c[:, 2:]
    def transform(block, occupied, virtual):
        return (np.einsum('pi,Ppq,qj->Pij', occupied, block, occupied),
                np.einsum('pa,Ppq,qb->Pab', virtual, block, virtual))
    monkeypatch.setattr(df_tda, '_mo_blocks', transform)
    return rng, tensor, co, cv


@pytest.mark.parametrize('blocksize', [1, 3])
@pytest.mark.parametrize('vectors', [1, 3, 7])
def test_fitted_mo_exchange_matches_native_ao_spin_and_batch_conventions(monkeypatch, tmp_path, blocksize, vectors):
    rng, tensor, co, cv = data(monkeypatch)
    cache = df_tda.DFExchangeTensor(FittedBlocks(tensor), co, cv, tmp_path,
                                   signature={'range': .33}, blocksize=blocksize)
    x = rng.normal(size=(vectors, 2, 3)) + 1j*rng.normal(size=(vectors, 2, 3))
    dm = 2*np.einsum('pa,xia,qi->xpq', cv, x, co)
    k = np.einsum('Ppr,xrs,Pqs->xpq', tensor, dm, tensor)
    reference = .5*np.einsum('pa,xpq,qi->xia', cv, k, co)
    np.testing.assert_allclose(cache.apply(x), reference, atol=2e-13, rtol=2e-13)


def test_complete_cache_reuses_transforms_and_rejects_corruption(monkeypatch, tmp_path):
    _, tensor, co, cv = data(monkeypatch)
    kwargs = dict(signature={'range': None}, blocksize=3)
    cache = df_tda.DFExchangeTensor(FittedBlocks(tensor), co, cv, tmp_path, **kwargs)
    def forbidden(*args):
        raise AssertionError('Do not retransform completed data')
    monkeypatch.setattr(df_tda, '_mo_blocks', forbidden)
    restored = df_tda.DFExchangeTensor(FittedBlocks(tensor), co, cv, tmp_path, **kwargs)
    assert restored.directory == cache.directory
    corrupt = np.load(cache.directory/'vv.npy', mmap_mode='r+')
    corrupt[0, 0, 0] += .01
    corrupt.flush()
    with pytest.raises(ValueError, match='checksum'):
        df_tda.DFExchangeTensor(FittedBlocks(tensor), co, cv, tmp_path, **kwargs)


@pytest.mark.parametrize('corrupt', [False, True])
def test_partial_cache_resumes_only_incomplete_blocks(monkeypatch, tmp_path, corrupt):
    _, tensor, co, cv = data(monkeypatch)
    original = df_tda._mo_blocks
    calls = []
    def interrupted(block, occupied, virtual):
        calls.append(len(block))
        if len(calls) == 2:
            raise InterruptedError('control')
        return original(block, occupied, virtual)
    monkeypatch.setattr(df_tda, '_mo_blocks', interrupted)
    kwargs = dict(signature={'range': None}, blocksize=3)
    with pytest.raises(InterruptedError):
        df_tda.DFExchangeTensor(FittedBlocks(tensor), co, cv, tmp_path, **kwargs)
    if corrupt:
        path=next(tmp_path.glob('*/vv.npy'))
        broken=np.load(path,mmap_mode='r+');broken[0,0,0]+=.01;broken.flush()
        with pytest.raises(ValueError,match='checksum'):
            df_tda.DFExchangeTensor(FittedBlocks(tensor), co, cv, tmp_path, **kwargs)
        return
    resumed=[]
    def continuing(block, occupied, virtual):
        resumed.append(len(block))
        return original(block, occupied, virtual)
    monkeypatch.setattr(df_tda, '_mo_blocks', continuing)
    cache = df_tda.DFExchangeTensor(FittedBlocks(tensor), co, cv, tmp_path, **kwargs)
    assert json.loads((cache.directory/'status.json').read_text())['completed_rows'] == 7
    assert resumed == [3,1]
    np.testing.assert_allclose(cache.oo, np.einsum('pi,Ppq,qj->Pij', co, tensor, co))


def test_changed_fitted_integrals_select_an_independent_cache(monkeypatch, tmp_path):
    _, tensor, co, cv = data(monkeypatch)
    first = df_tda.DFExchangeTensor(FittedBlocks(tensor), co, cv, tmp_path, signature={})
    changed = tensor.copy(); changed[0] *= 1.01
    second = df_tda.DFExchangeTensor(FittedBlocks(changed), co, cv, tmp_path, signature={})
    assert first.directory != second.directory


@pytest.mark.parametrize('legacy', [False, True])
def test_range_separation_weights_follow_native_branches(monkeypatch, legacy):
    pyscf = pytest.importorskip('pyscf')
    from pyscf import dft, gto
    mol = gto.Mole(); mol.spin = 0
    mf = dft.RKS(mol)
    ni = SimpleNamespace(is_hybrid_xc=lambda xc: True,
                         rsh_and_hybrid_coeff=lambda xc, spin: (.33, .65, .19))
    if legacy:
        ni.libxc = SimpleNamespace(is_hybrid_xc=ni.is_hybrid_xc)
        del ni.is_hybrid_xc
    mf._numint = ni
    assert df_tda.exchange_terms(mf) == [(None, .19), (.33, .65-.19)]
    ni.rsh_and_hybrid_coeff = lambda xc, spin: (.3, 0., .2)
    assert df_tda.exchange_terms(mf) == [(-.3, .2)]
    ni.rsh_and_hybrid_coeff = lambda xc, spin: (.3, .8, 0.)
    assert df_tda.exchange_terms(mf) == [(.3, .8)]


def test_prepared_operator_rejects_changed_orbitals_and_isolates_metadata():
    from matrix_pyscf.tda_operator import PreparedTDAOperator, _reference_signature
    mol=SimpleNamespace(_atm=np.zeros((1,6),int),_bas=np.zeros((1,8),int),
                        _env=np.zeros(8),_ecpbas=np.empty((0,8),int),cart=False,charge=0,spin=0)
    mf=SimpleNamespace(mol=mol,mo_coeff=np.eye(2),mo_occ=np.array([2.,0.]),
                       mo_energy=np.array([-.3,.2]),xc='HF')
    prepared=PreparedTDAOperator(id(mf),_reference_signature(mf),
        (lambda v:v,np.ones(1),np.ones((3,1)),{'origin_bohr':[0.,0.,0.]}))
    metadata=prepared.for_reference(mf)[3];metadata['origin_bohr'][0]=1.
    assert prepared.for_reference(mf)[3]['origin_bohr']==[0.,0.,0.]
    mf.mo_coeff[0,0]+=.01
    with pytest.raises(ValueError,match='changed reference'):
        prepared.for_reference(mf)
