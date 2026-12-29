import json
from pathlib import Path
import numpy as np
import pytest
from matrix_core.cpu_resources import CPUThreadBudget
from matrix_pyscf.response_checkpoint import ResponseActionArchive, atomic_npz
from matrix_numerics.sternheimer import shifted_product_initial_guess


def identity():
    return dict(reference_sha256='a'*64,operator_signature='b'*64,dimension=6,capacity=4)


def test_nested_cpu_budget_rejects_oversubscription():
    with pytest.raises(ValueError,match='exceed'):
        CPUThreadBudget(16,2,2,32)
    with pytest.raises(ValueError):CPUThreadBudget(True,1,1,32)
    budget=CPUThreadBudget(16,1,2,32)
    assert budget.environment()['VECLIB_MAXIMUM_THREADS']=='1'
    assert budget.environment()['OMP_MAX_ACTIVE_LEVELS']=='1'


def test_thread_budget_restores_runtime_after_exception():
    from threadpoolctl import threadpool_info
    def pools():return {(p['filepath'],p['user_api']):p['num_threads'] for p in threadpool_info()}
    before=pools()
    with pytest.raises(RuntimeError,match='intentional'):
        with CPUThreadBudget(2,1,1,32).activate() as report:
            assert report['openmp']==2
            assert all(p['num_threads']==1 for p in threadpool_info() if p['user_api']=='blas')
            raise RuntimeError('intentional')
    assert pools()==before


def test_original_nonhermitian_products_restore_full_shifted_solution(tmp_path):
    # Triangular non-normal operator with a near-laser pair; no Hermitian or
    # positive-curvature assumptions are valid for this response fixture.
    a=np.diag([.081,.089,.092,.2,.3,.5])+np.diag([.02,-.03,.04,.05,-.02],1)
    b=np.array([1.,-.3,.5,.7,-.2,.1],complex);z=.088+.0037j
    with ResponseActionArchive(tmp_path,**dict(identity(),capacity=8)) as archive:
        for v in np.eye(6):archive.append(v,a@v)
    with ResponseActionArchive(tmp_path,**dict(identity(),capacity=8)) as archive:
        x=archive.initial_guess(b,-z)
        np.testing.assert_allclose(x,np.linalg.solve(a-z*np.eye(6),b),rtol=1e-11,atol=1e-11)
        assert np.linalg.norm((a-z*np.eye(6))@x-b)/np.linalg.norm(b)<1e-12
        # Exactly the same unshifted products can initialize another frequency.
        z2=.084+.0037j;x2=archive.initial_guess(b,-z2)
        assert np.linalg.norm((a-z2*np.eye(6))@x2-b)/np.linalg.norm(b)<1e-12


def test_checkpoint_writer_lock_and_operator_identity(tmp_path):
    with ResponseActionArchive(tmp_path,**identity()) as archive:
        archive.append(np.ones(6),np.arange(6.))
        with pytest.raises(BlockingIOError):ResponseActionArchive(tmp_path,**identity())
    with pytest.raises(ValueError,match='another original operator'):
        ResponseActionArchive(tmp_path,**dict(identity(),operator_signature='c'*64))


def test_corrupt_product_cannot_seed_a_response(tmp_path):
    with ResponseActionArchive(tmp_path,**identity()) as archive:
        archive.append(np.ones(6),np.arange(6.))
    state=json.loads((tmp_path/'index.json').read_text());file=tmp_path/state['entries'][0]['file']
    atomic_npz(file,vector=np.ones(6),product=np.arange(6.)+.1)
    with pytest.raises(ValueError,match='checksum'):ResponseActionArchive(tmp_path,**identity())


def test_interrupted_publication_preserves_previous_checkpoint(tmp_path,monkeypatch):
    from matrix_pyscf import response_checkpoint as module
    with ResponseActionArchive(tmp_path,**identity()) as archive:
        archive.append(np.ones(6),np.arange(6.))
        previous=(tmp_path/'index.json').read_bytes()
        def fail(*args,**kwargs):raise OSError('simulated interruption')
        with monkeypatch.context() as patch:
            patch.setattr(module,'atomic_json_write',fail)
            with pytest.raises(OSError):archive.append(np.arange(6.),np.ones(6))
        assert (tmp_path/'index.json').read_bytes()==previous
    with ResponseActionArchive(tmp_path,**identity()) as restored:
        assert len(restored.pairs)==1
        restored.append(np.arange(6.),np.ones(6))
        assert len(restored.pairs)==2


def test_capacity_bounds_storage_without_changing_original_products(tmp_path):
    with ResponseActionArchive(tmp_path,**identity()) as archive:
        for k in range(10):archive.append(np.ones(6)*(k+1),np.ones(6)*2*(k+1))
        assert len(archive.pairs)==4
        assert len(list(tmp_path.glob('action-*.npz')))==4
        np.testing.assert_array_equal(archive.pairs[0][0],np.ones(6)*7)


def test_partial_archive_is_an_initial_guess_not_a_certified_solution(tmp_path):
    a=np.diag(np.arange(1.,7.));b=np.ones(6)
    with ResponseActionArchive(tmp_path,**identity()) as archive:
        archive.append(np.eye(6)[0],a[:,0])
        x=archive.initial_guess(b,.01j)
        residual=np.linalg.norm((a+.01j*np.eye(6))@x-b)
        assert 1e-9<residual<np.linalg.norm(b)
    with pytest.raises(ValueError):shifted_product_initial_guess(np.ones((2,6)),np.ones((2,5)),b,shift=0)


def test_atomic_npz_keeps_previous_file_if_write_is_interrupted(tmp_path,monkeypatch):
    path=tmp_path/'accepted.npz';atomic_npz(path,vector=np.ones(6));before=path.read_bytes()
    def fail(*args,**kwargs):raise OSError('interrupted array write')
    with monkeypatch.context() as patch:
        patch.setattr(np,'savez',fail)
        with pytest.raises(OSError):atomic_npz(path,vector=np.zeros(6))
    assert path.read_bytes()==before


def test_output_producer_lock_is_released_after_exception(tmp_path):
    from matrix_pyscf.response_checkpoint import exclusive_response_run
    with pytest.raises(RuntimeError):
        with exclusive_response_run(tmp_path):
            with pytest.raises(BlockingIOError):
                with exclusive_response_run(tmp_path):pass
            raise RuntimeError('interrupted producer')
    with exclusive_response_run(tmp_path):pass


def test_recovered_guess_still_passes_a_full_original_gmres_solve(tmp_path):
    from scipy.sparse.linalg import gmres
    rng=np.random.default_rng(42);a=np.diag(np.linspace(.07,.4,6))+rng.normal(size=(6,6))*.003
    b=rng.normal(size=6)+1j*rng.normal(size=6);z=.088+.0037j
    with ResponseActionArchive(tmp_path,**identity()) as archive:
        for v in np.eye(6)[:3]:archive.append(v,a@v)
        seed=archive.initial_guess(b,-z)
    solution,code=gmres(a-z*np.eye(6),b,x0=seed,rtol=2e-10,atol=0,restart=50,maxiter=40)
    assert code==0
    assert np.linalg.norm((a-z*np.eye(6))@solution-b)/np.linalg.norm(b)<1e-9
    np.testing.assert_allclose(solution,np.linalg.solve(a-z*np.eye(6),b),rtol=1e-9,atol=1e-9)


def test_legacy_migration_requires_both_qualified_artifacts(tmp_path):
    import importlib.util
    script=Path(__file__).resolve().parents[1]/'tools/benchmarks/resume_response_after_frequency.py'
    spec=importlib.util.spec_from_file_location('response_migration_test',script)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    atomic_npz(tmp_path/'reference-orbitals.npz',reference_sha256='a'*64)
    atomic_npz(tmp_path/'solution-0.npz',reference_sha256='a'*64,relative_residual=1e-11)
    assert not module.frequency_ready(tmp_path,0)
    atomic_npz(tmp_path/'field-0.npz',fields=np.eye(3,dtype=complex))
    assert module.frequency_ready(tmp_path,0)
    atomic_npz(tmp_path/'solution-0.npz',reference_sha256='b'*64,relative_residual=1e-11)
    assert not module.frequency_ready(tmp_path,0)
    atomic_npz(tmp_path/'solution-0.npz',reference_sha256='a'*64,relative_residual=1e-5)
    assert not module.frequency_ready(tmp_path,0)
    (tmp_path/'field-0.npz').write_bytes(b'PK\x03\x04')
    assert not module.frequency_ready(tmp_path,0)


def test_qualified_frequency_migration_preserves_data_and_process_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "40")
    import importlib.util,subprocess,sys,time,platform,argparse
    script=Path(__file__).resolve().parents[1]/'tools/benchmarks/resume_response_after_frequency.py'
    spec=importlib.util.spec_from_file_location('response_migration_execution_test',script)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    atomic_npz(tmp_path/'reference-orbitals.npz',reference_sha256='a'*64)
    atomic_npz(tmp_path/'solution-0.npz',reference_sha256='a'*64,relative_residual=1e-11)
    atomic_npz(tmp_path/'field-0.npz',fields=np.eye(3,dtype=complex))
    original=(tmp_path/'solution-0.npz').read_bytes();marker=tmp_path/'replacement-done'
    child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)','response-migration-dummy'])
    try:
        args=argparse.Namespace(compute_host=platform.node(),directory=tmp_path,pid=child.pid,
            expected_command='response-migration-dummy',frequency=0,timeout=2.,poll=.01,
            old_log=None,new_log=tmp_path/'replacement.log')
        replacement=[sys.executable,'-c',f'from pathlib import Path; Path({str(marker)!r}).write_text("done")']
        result=module.migrate(args,replacement)
        child.wait(timeout=5)
        for _ in range(100):
            if marker.exists():break
            time.sleep(.02)
        assert marker.read_text()=='done'
        assert (tmp_path/'solution-0.npz').read_bytes()==original
        assert (Path(result['preserved_directory'])/'solution-0.npz').read_bytes()==original
        assert result['thresholds_changed'] is False
    finally:
        if child.poll() is None:child.kill();child.wait()


def test_reordered_index_cannot_overwrite_saved_products(tmp_path):
    with ResponseActionArchive(tmp_path,**identity()) as archive:
        archive.append(np.ones(6),np.arange(6.))
    state=json.loads((tmp_path/'index.json').read_text());state['next_sequence']=-1
    (tmp_path/'index.json').write_text(json.dumps(state))
    before=(tmp_path/'action-00000000.npz').read_bytes()
    with pytest.raises(ValueError,match='archive index'):ResponseActionArchive(tmp_path,**identity())
    assert (tmp_path/'action-00000000.npz').read_bytes()==before
