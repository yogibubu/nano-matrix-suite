"""Safeguards for continuing a native response from preserved Ritz vectors."""
import importlib.util
import hashlib
import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "contact_benchmark", Path(__file__).parents[1] / "tools/benchmarks/verify_pyridine_metal_contact.py"
)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


@pytest.mark.parametrize('changed', [None, 'geometry', 'optical', 'checksum', 'scf'])
def test_response_initial_guesses_bind_the_frozen_reference(tmp_path, changed):
    (tmp_path/'geometry.json').write_text('{}')
    restart=tmp_path/'response-restart';restart.mkdir()
    vectors=np.ones((2,3,4), complex)
    path=restart/'initial-vectors.npz';np.savez(path,vectors=vectors)
    reference=dict(laser_nm=514.5,damping_hartree=.0037)
    fingerprints=dict(mo_coeff='qualified')
    status=dict(schema='matrix.pyscf.response_initial_vectors.v1',
                initial_guess_only=True,accepted_response=False,
                scf_array_sha256=fingerprints,
                geometry_sha256=hashlib.sha256((tmp_path/'geometry.json').read_bytes()).hexdigest(),
                initial_vectors_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),**reference)
    if changed == 'geometry':status['geometry_sha256']='different'
    if changed == 'optical':status['laser_nm']=532.
    if changed == 'checksum':status['initial_vectors_sha256']='different'
    if changed == 'scf':status['scf_array_sha256']={}
    (restart/'initial-vectors.json').write_text(json.dumps(status))
    if changed:
        with pytest.raises(ValueError,match='another reference'):
            benchmark.response_restart_vectors(tmp_path,reference,fingerprints)
    else:
        np.testing.assert_array_equal(
            benchmark.response_restart_vectors(tmp_path,reference,fingerprints),vectors)


@pytest.mark.parametrize('changed',[False,True])
def test_restored_pairs_are_checked_with_the_actual_electronic_action(tmp_path,changed):
    restart=tmp_path/'response-restart';restart.mkdir()
    vectors=np.eye(5)[:3];matrix=np.diag(np.arange(1.,6.))
    products=vectors@matrix
    path=restart/'operator-pairs.npz';np.savez(path,vectors=vectors,products=products)
    (restart/'initial-vectors.json').write_text(json.dumps(dict(
        operator_pairs_require_action_check=True,
        operator_pairs_sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
    action=matrix+.01*np.eye(5) if changed else matrix
    if changed:
        with pytest.raises(RuntimeError,match='differ'):
            benchmark.response_restart_pairs(tmp_path,lambda x:action@x)
    else:
        actual,_=benchmark.response_restart_pairs(tmp_path,lambda x:action@x)
        np.testing.assert_array_equal(actual,vectors)


@pytest.mark.parametrize('changed',[None,'model','optical','scf','archive'])
def test_native_component_certificate_requires_the_same_frozen_problem(monkeypatch,tmp_path,changed):
    from matrix_pyscf import tda_operator
    monkeypatch.setattr(tda_operator,'_reference_signature',lambda mf:'frozen-reference')
    mf=SimpleNamespace(mo_coeff=np.eye(5),mo_occ=np.array([2.,2.,0.,0.,0.]),
        mo_energy=np.arange(5.)*.1,e_tot=np.asarray(-1.))
    hashes=benchmark.scf_array_fingerprints(mf.__dict__)
    signature=dict(xc='CAM-B3LYP',grid_level=4)
    reference=dict(laser_nm=514.5,damping_hartree=.0037)
    vectors=np.zeros((2,3,6),complex)
    path=tmp_path/'response-components.npz'
    np.savez(path,response_vectors=vectors,recycle_vectors=np.eye(6)[:2],recycle_products=np.eye(6)[:2])
    status=dict(schema='matrix.pyscf.qualified_response_components.v1',
        scf_array_sha256=hashes,electronic_model=signature,
        reference_signature='frozen-reference',diagnostics=[dict(branch=-1,axis=0,
        relative_residual=1e-10,cached_operator_relative_residual=1e-10)],
        archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),**reference)
    previous=dict(scf_array_sha256=hashes,electronic_model=signature,response_tolerance=1e-9)
    (tmp_path/'response-components.json').write_text(json.dumps(status))
    if changed=='model':signature=dict(xc='B3LYP',grid_level=4)
    if changed=='optical':reference=dict(laser_nm=532.,damping_hartree=.0037)
    if changed=='scf':mf.mo_energy=mf.mo_energy+.001
    if changed=='archive':np.savez(path,response_vectors=vectors+1.)
    if changed:
        with pytest.raises(ValueError,match='another frozen'):
            benchmark.qualified_component_checkpoint(tmp_path,mf,signature,reference,previous)
    else:
        certificate,pairs=benchmark.qualified_component_checkpoint(tmp_path,mf,signature,reference,previous)
        assert certificate.reference_signature=='frozen-reference'
        assert certificate.vectors.shape==(2,3,6)
        assert len(pairs[0])==2


def test_preserved_native_action_accepts_a_rotated_ritz_basis(tmp_path):
    a = np.diag(np.arange(1., 6.))
    seed = np.eye(5)[:3]
    mixing = np.array([[.6, .8, 0], [-.8, .6, 0], [0, 0, 1]])
    action = benchmark.checked_restart_action(lambda x: x @ a, seed, seed @ a, tmp_path)
    actual = action(mixing @ seed)
    np.testing.assert_allclose(actual, mixing @ seed @ a, atol=1e-14)
    assert json.loads((tmp_path / 'resumed-operator-check.json').read_text())['passed']


def test_preserved_native_action_rejects_a_changed_operator(tmp_path):
    seed = np.eye(5)[:3]
    a = np.diag(np.arange(1., 6.))
    changed = a.copy()
    changed[0, 0] += .01
    action = benchmark.checked_restart_action(lambda x: x @ changed, seed, seed @ a, tmp_path)
    with pytest.raises(RuntimeError, match='differs'):
        action(seed)
    assert not json.loads((tmp_path / 'resumed-operator-check.json').read_text())['passed']


def test_native_tda_checkpoint_is_restored_with_the_spin_normalization(tmp_path):
    energies = [.07,.08,.09]
    vectors = np.eye(6)[:3]
    saved = dict(energies_hartree=energies)
    native = dict(e=energies,xy=[(v.reshape(2,3)/np.sqrt(2),0) for v in vectors])
    restored=benchmark.cached_preconditioner_vectors(tmp_path,tmp_path,saved,lambda *args:native)
    np.testing.assert_allclose(restored,vectors.T,rtol=0,atol=1e-15)


def test_cached_preconditioner_rejects_another_scf_reference(tmp_path):
    snapshot=tmp_path/'snapshot';snapshot.mkdir()
    (snapshot/'tda-ritz-checkpoint.json').write_text(json.dumps(dict(scf_array_sha256={'mo_coeff':'wrong'})))
    saved=dict(energies_hartree=[.07,.08,.09],source_snapshot='snapshot',
               signature=dict(scf_array_sha256={'mo_coeff':'expected'}))
    with pytest.raises(ValueError,match='different SCF'):
        benchmark.cached_preconditioner_vectors(tmp_path,tmp_path,saved,lambda *args:None)


@pytest.mark.parametrize("allocation,expected", [("8", 8), (None, 24)])
def test_contact_execution_respects_the_thread_allocation(monkeypatch, tmp_path, allocation, expected):
    pyscf = pytest.importorskip("pyscf")
    if allocation is None:
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    else:
        monkeypatch.setenv("OMP_NUM_THREADS", allocation)

    class BeforeElectronicWork(RuntimeError):
        pass

    original_threads = pyscf.lib.num_threads

    def stop_after_allocation(count=None):
        if count is None:
            return original_threads()
        assert count == expected
        raise BeforeElectronicWork

    monkeypatch.setattr(pyscf.lib, "num_threads", stop_after_allocation)
    with pytest.raises(BeforeElectronicWork):
        benchmark.point(tmp_path, "Ag", "1", "minus")


def test_contact_execution_rejects_a_zero_thread_budget(monkeypatch, tmp_path):
    pytest.importorskip("pyscf")
    monkeypatch.setenv("OMP_NUM_THREADS", "0")
    with pytest.raises(ValueError, match="positive integer"):
        benchmark.point(tmp_path, "Ag", "1", "minus")
