"""Compiled auxiliary contractions retain every term and complex phase."""
import numpy as np
import pytest
from matrix_pyscf.native_df_exchange import compiled_exchange,compiled_exchange_module


@pytest.mark.parametrize('complex_vectors',[False,True])
@pytest.mark.parametrize('threads',[1,2])
def test_compiled_exchange_matches_the_full_unsymmetric_contraction(complex_vectors,threads):
    if compiled_exchange_module() is None:pytest.skip('Optional compiled response extension is not built')
    rng=np.random.default_rng(216)
    oo=rng.normal(size=(7,3,3));vv=rng.normal(size=(7,5,5));x=rng.normal(size=(2,3,5))
    if complex_vectors:x=x+1j*rng.normal(size=x.shape)
    before=[a.copy() for a in (oo,vv,x)]
    expected=np.einsum('Pij,xjb,Pab->xia',oo,x,vv)
    actual=compiled_exchange(oo,vv,x,threads=threads)
    np.testing.assert_allclose(actual,expected,rtol=3e-13,atol=3e-13)
    for a,b in zip((oo,vv,x),before,strict=True):np.testing.assert_array_equal(a,b)


def test_native_buffers_reject_invalid_layouts_and_dimensions():
    module=compiled_exchange_module()
    if module is None:pytest.skip('Optional compiled response extension is not built')
    oo=np.ones((4,2,2));vv=np.ones((4,3,3));x=np.ones((1,2,3));out=np.zeros_like(x)
    with pytest.raises(ValueError,match='contiguous'):
        module.exchange(oo[::-1],vv,x,out,1)
    with pytest.raises(ValueError,match='Incompatible'):
        module.exchange(oo,vv,x,out,0)
    with pytest.raises(ValueError,match='Incompatible'):
        module.exchange(oo,vv[:,:2,:2].copy(),x,out,1)


@pytest.mark.parametrize('complex_vectors',[False,True])
def test_production_cache_selects_compiled_exchange_without_retransforming(monkeypatch,complex_vectors):
    from types import SimpleNamespace
    from matrix_pyscf.df_tda import DFExchangeTensor
    if compiled_exchange_module() is None:pytest.skip('Optional compiled response extension is not built')
    rng=np.random.default_rng(217)
    cache=SimpleNamespace(oo=rng.normal(size=(7,3,3)),vv=rng.normal(size=(7,5,5)),
                          no=3,nv=5,naux=7,blocksize=3)
    x=rng.normal(size=(2,3,5))
    if complex_vectors:x=x+1j*rng.normal(size=x.shape)
    monkeypatch.setenv('MATRIX_PYSCF_DF_CONTRACTION','python')
    reference=DFExchangeTensor.apply(cache,x)
    monkeypatch.setenv('MATRIX_PYSCF_DF_CONTRACTION','compiled')
    actual=DFExchangeTensor.apply(cache,x)
    np.testing.assert_allclose(actual,reference,rtol=3e-13,atol=3e-13)
