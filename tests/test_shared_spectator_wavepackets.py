from types import SimpleNamespace
import numpy as np
import pytest
from matrix_trinity.vibronic_sparse import SparseSpectatorObservable


def observable(rows=(0,1,2),complex_case=False):
    owner=object.__new__(SparseSpectatorObservable)
    owner._shared_wavepackets=owner._shared_wavepacket_rows=None
    owner.spectator_modes=np.array([1])
    owner.zero=0
    coeff=np.array([.8,.6j if complex_case else .6])
    owner.initial=SimpleNamespace(eigenvectors=coeff[:,None])
    final=np.zeros((len(rows),2),np.int64);final[:,0]=rows
    owner.kernel=SimpleNamespace(initial=np.array([[0,0],[1,0]],np.int64),final=final,
        matrix=np.eye(4),linear=np.arange(4.),ground=.7,calls=0)
    def evaluate(modes,occupations):
        owner.kernel.calls+=1
        return (final[:,0,None]+1)*(np.arange(2)[None,:]+1)*(1+sum(occupations))*.7
    owner.kernel.evaluate=evaluate
    return owner


@pytest.mark.parametrize('complex_case',[False,True])
def test_exact_packets_subset_permutation_and_hits(complex_case):
    source=observable(complex_case=complex_case);small=observable((2,0),complex_case)
    q=np.array([3])
    expected=small._contracted_wavepacket(q)
    small.reuse_wavepackets_from(source)
    for actual,wanted in zip(small._contracted_wavepacket(q),expected):np.testing.assert_allclose(actual,wanted,atol=1e-15)
    source._contracted_wavepacket(q)
    assert source.kernel.calls==1 and source._shared_wavepackets.hits==1
    assert small.kernel.calls==1


@pytest.mark.parametrize('attribute',['matrix','linear','ground','initial_coefficients','spectators'])
def test_mismatch_rejected(attribute):
    source=observable();target=observable()
    if attribute=='initial_coefficients':target.initial.eigenvectors[0,0]+=.01
    elif attribute=='spectators':target.spectator_modes=np.array([0])
    elif attribute=='ground':target.kernel.ground+=.01
    else:getattr(target.kernel,attribute).flat[0]+=.01
    with pytest.raises(ValueError):target.reuse_wavepackets_from(source)
    assert source._shared_wavepackets is None


def test_missing_basis_rows_rejected():
    with pytest.raises(ValueError):observable((3,)).reuse_wavepackets_from(observable())


def test_byte_guard_and_lru_eviction():
    source=observable();source.reuse_wavepackets_from(source,maximum_cache_bytes=48)
    for q in ([0],[1],[0]):source._contracted_wavepacket(q)
    assert source._shared_wavepackets.bytes<=48
    assert source._shared_wavepackets.evaluations==3
    with pytest.raises(ValueError):observable().reuse_wavepackets_from(source,maximum_cache_bytes=49)


def test_too_small_cache_does_not_change_values():
    source=observable();source.reuse_wavepackets_from(source,maximum_cache_bytes=1)
    first=source._contracted_wavepacket([1]);second=source._contracted_wavepacket([1])
    assert source._shared_wavepackets.bytes==0
    for a,b in zip(first,second):np.testing.assert_array_equal(a,b)


def test_streaming_model_hash_is_byte_identical():
    import hashlib
    for array in (np.arange(31.),np.arange(12,dtype=np.int64).reshape(3,4),
                  np.array([1+2j,3+4j]),np.empty((0,2))):
        array=np.ascontiguousarray(array)
        assert hashlib.sha256(array.tobytes()).digest()==hashlib.sha256(memoryview(array).cast('B') if array.size else b'').digest()
