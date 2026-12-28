"""Metric transport and duplicate-queue guards for fixed-solute MC regions."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pytest
from scipy.linalg import fractional_matrix_power


def load_mc():
    root=Path(__file__).parents[1]
    for p in (root,root/'examples/pyridine_explicit_solvent',root/'examples/pyridine_vibronic',root/'examples/indole_nonadiabatic'):
        sys.path.insert(0,str(p))
    import run_centroid_mc
    return run_centroid_mc


def test_active_subspace_and_metric_are_preserved():
    module=load_mc();rng=np.random.default_rng(26)
    x=rng.normal(size=(12,12));metric=x.T@x+np.eye(12);c=fractional_matrix_power(metric,-.5)
    active=c[:,[3,4,5]];occupied=c[:,:7]
    result,report=module.initial_orbitals(metric,occupied,active,4)
    np.testing.assert_allclose(result.T@metric@result,np.eye(12),atol=1e-10)
    np.testing.assert_allclose(result[:,4:7]@result[:,4:7].T,active@active.T,atol=1e-10)
    assert report['metric_orthonormality_residual']<1e-10


def test_active_orbital_rotation_does_not_change_subspace():
    module=load_mc();rng=np.random.default_rng(40);x=rng.normal(size=(12,12))
    metric=x.T@x+np.eye(12);c=fractional_matrix_power(metric,-.5);rotation=np.linalg.qr(rng.normal(size=(3,3)))[0]
    a,_=module.initial_orbitals(metric,c[:,:7],c[:,[3,4,5]],4)
    b,_=module.initial_orbitals(metric,c[:,:7],c[:,[3,4,5]]@rotation,4)
    np.testing.assert_allclose(a[:,4:7]@a[:,4:7].T,b[:,4:7]@b[:,4:7].T,atol=1e-10)


def test_duplicate_coordinator_does_not_start_native_work(tmp_path,monkeypatch):
    module=load_mc();(tmp_path/'MC_queue.json').write_text(json.dumps(dict(status='HF_OR_MC_RUNNING',pid=777)))
    monkeypatch.setattr(module.socket,'getfqdn',lambda:'oracle.sns.it')
    monkeypatch.setattr(module.subprocess,'check_output',lambda *a,**k:'python run_centroid_mc.py campaign')
    monkeypatch.setattr(sys,'argv',['run_centroid_mc.py',str(tmp_path)])
    module.main()
    assert not list(tmp_path.glob('*/MC/hf.gjf'))


def test_native_runtime_selection_requires_the_activated_source(monkeypatch):
    module=load_mc()
    monkeypatch.setattr(module.socket,'getfqdn',lambda:'oracle.sns.it')
    record=dict(status='INSTALLED',host='oracle.sns.it',source_commit='obsolete',base='/native/utilities')
    monkeypatch.setattr(module.subprocess,'check_output',lambda *a,**k:json.dumps(record))
    with pytest.raises(RuntimeError,match='activated enhanced GDV'):
        module.qualified_gdv()
    record['source_commit']=module.GDV_SOURCE_COMMIT
    assert module.qualified_gdv()==Path('/native/utilities')
    record['host']='another.host'
    with pytest.raises(RuntimeError,match='different host'):
        module.qualified_gdv()
