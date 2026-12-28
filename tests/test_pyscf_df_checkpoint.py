"""Native AO fitting data survive restarts without rebuilding integrals."""
import numpy as np
import pytest
from matrix_pyscf.df_checkpoint import native_ao_auxiliary_size


def test_native_integrals_restore_exactly_without_build_and_reject_corruption(monkeypatch,tmp_path):
    pytest.importorskip('pyscf')
    from pyscf import gto,df,lib
    lib.num_threads(1)
    mol=gto.M(atom='H 0 0 0; H 0 0 .74',basis='sto-3g',verbose=0)
    monkeypatch.setenv('MATRIX_PYSCF_AO_DF_CHECKPOINT','1')
    fitting=df.DF(mol)
    size=native_ao_auxiliary_size(fitting,tmp_path,signature={'range':None})
    expected=np.concatenate(list(fitting.loop()))
    restored=df.DF(mol)
    def forbidden(*args,**kwargs):raise AssertionError('Do not rebuild completed native integrals')
    monkeypatch.setattr(restored,'build',forbidden)
    assert native_ao_auxiliary_size(restored,tmp_path,signature={'range':None})==size
    np.testing.assert_array_equal(np.concatenate(list(restored.loop())),expected)
    assert isinstance(restored._cderi,np.ndarray)
    low_memory=df.DF(mol);low_memory.max_memory=0
    assert native_ao_auxiliary_size(low_memory,tmp_path,signature={'range':None})==size
    assert isinstance(low_memory._cderi,str)
    np.testing.assert_array_equal(np.concatenate(list(low_memory.loop())),expected)
    import h5py
    path=next(tmp_path.glob('native-ao/*/integrals.h5'))
    with h5py.File(path,'r+') as archive:archive['j3c'][0,0]+=.01
    with pytest.raises(ValueError,match='content check'):
        native_ao_auxiliary_size(df.DF(mol),tmp_path,signature={'range':None})


def test_explicit_user_fitting_data_are_never_replaced(monkeypatch,tmp_path):
    pytest.importorskip('pyscf')
    from pyscf import gto,df,lib
    lib.num_threads(1)
    mol=gto.M(atom='H 0 0 0; H 0 0 .74',basis='sto-3g',verbose=0)
    monkeypatch.setenv('MATRIX_PYSCF_AO_DF_CHECKPOINT','1')
    fitting=df.DF(mol);supplied=np.ones((4,3));fitting._cderi=supplied
    assert native_ao_auxiliary_size(fitting,tmp_path,signature={})==4
    assert fitting._cderi is supplied and not list(tmp_path.iterdir())


def test_already_built_native_integrals_are_saved_without_replacing_or_rebuilding(monkeypatch,tmp_path):
    pytest.importorskip('pyscf')
    from pyscf import gto,df,lib
    lib.num_threads(1)
    mol=gto.M(atom='H 0 0 0; H 0 0 .74',basis='sto-3g',verbose=0)
    fitting=df.DF(mol);size=fitting.get_naoaux();original=fitting._cderi
    monkeypatch.setenv('MATRIX_PYSCF_AO_DF_CHECKPOINT','1')
    def forbidden(*args,**kwargs):raise AssertionError('The completed AO data must be reused')
    monkeypatch.setattr(fitting,'build',forbidden)
    assert native_ao_auxiliary_size(fitting,tmp_path,signature={})==size
    assert fitting._cderi is original and list(tmp_path.glob('native-ao/*/status.json'))
    restored=df.DF(mol);monkeypatch.setattr(restored,'build',forbidden)
    assert native_ao_auxiliary_size(restored,tmp_path,signature={})==size
    np.testing.assert_array_equal(np.concatenate(list(restored.loop())),np.concatenate(list(fitting.loop())))
