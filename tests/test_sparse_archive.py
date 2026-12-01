"""Standard sparse NPZ semantics and atomic failure handling."""
import numpy as np
import pytest
from scipy import sparse

from matrix_core.sparse_archive import save_sparse_archive


@pytest.mark.parametrize('format',['csr','csc','bsr','dia','coo'])
@pytest.mark.parametrize('kind',['matrix','array'])
def test_sparse_archive_is_compatible_with_scipy(tmp_path,format,kind):
    constructor=getattr(sparse,format+'_'+kind)
    source=constructor(np.array([[0.,2.+3j,0.],[1.-2j,0.,4.]]))
    path=save_sparse_archive(tmp_path/'matrix.npz',source)
    loaded=sparse.load_npz(path)
    assert type(loaded) is type(source)
    assert loaded.format==source.format
    np.testing.assert_array_equal(loaded.toarray(),source.toarray())
    np.testing.assert_array_equal(loaded.data,source.data)


def test_uncompressed_archive_preserves_explicit_zeros_and_duplicates(tmp_path):
    source=sparse.csr_matrix((np.array([0.,2.,-2.]),np.array([1,0,0]),np.array([0,3,3])),shape=(2,2))
    save_sparse_archive(tmp_path/'matrix.npz',source,compression_level=0)
    loaded=sparse.load_npz(tmp_path/'matrix.npz')
    for name in ('data','indices','indptr'):
        np.testing.assert_array_equal(getattr(loaded,name),getattr(source,name))


@pytest.mark.parametrize('level',[1,6])
def test_explicit_compression_preserves_all_arrays(tmp_path,level):
    source=sparse.eye(10,format='csr')
    save_sparse_archive(tmp_path/'matrix.npz',source,compression_level=level)
    loaded=sparse.load_npz(tmp_path/'matrix.npz')
    for name in ('data','indices','indptr'):
        np.testing.assert_array_equal(getattr(source,name),getattr(loaded,name))


def test_write_failure_preserves_existing_archive_and_cleans_temporary(tmp_path,monkeypatch):
    path=tmp_path/'matrix.npz';path.write_bytes(b'previous bytes')
    def fail(*args,**kwargs):raise RuntimeError('write failed')
    monkeypatch.setattr(np,'save',fail)
    with pytest.raises(RuntimeError,match='write failed'):
        save_sparse_archive(path,sparse.eye(2,format='csr'))
    assert path.read_bytes()==b'previous bytes'
    assert list(tmp_path.iterdir())==[path]


@pytest.mark.parametrize('level',[-1,10,True,1.5])
def test_invalid_compression_level_is_rejected(tmp_path,level):
    with pytest.raises(ValueError):
        save_sparse_archive(tmp_path/'matrix.npz',sparse.eye(2,format='csr'),compression_level=level)


def test_unsupported_format_or_dense_input_is_rejected(tmp_path):
    with pytest.raises(NotImplementedError):
        save_sparse_archive(tmp_path/'matrix.npz',sparse.eye(2,format='lil'))
    with pytest.raises(TypeError):save_sparse_archive(tmp_path/'matrix.npz',np.eye(2))
