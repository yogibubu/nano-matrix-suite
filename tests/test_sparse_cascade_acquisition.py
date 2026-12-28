"""Phase-coherent projection and preservation of the archived kinetic metric."""
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.sparse import csc_matrix

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
from run_sparse_cascade import projected_rates
from prepare_cascade_case import load_field
from replay_verified_cascade import propagate
from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2
from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
from cascade_pair_inventory import CanonicalPairInventory, SparsePairCoverage, restore_pair_coverage
from run_sparse_cascade import validate_cache_provenance, DENSE_COVERAGE_PREDECESSOR


def test_live_session_reuses_complete_state_and_rejects_changed_journal(tmp_path, monkeypatch):
    import json
    import run_sparse_cascade as runner
    case, model, output = (tmp_path/name for name in ('case', 'model', 'output'))
    for directory in (case, model, output/'bare_parts'):
        directory.mkdir(parents=True)
    np.savez(case/'field.npz', marker=1)
    np.savez(case/'dipole.npz', marker=1)
    np.savez(model/'reference.npz', states=np.array([[0], [1], [2]]),
             energies_cm=np.array([0., 100., 220.]), identity='fixed', block_count=0)
    np.savez(model/'preparation.npz', initial_population=np.array([0., 0., 1.]),
             frequency_edges_cm=np.arange(0., 301., 10.))
    pairs=np.array([[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]])
    np.savez(output/'bare_parts/part_00000000.npz', identity='fixed', pairs=pairs,
             orders=np.zeros((len(pairs), 3, 6)))
    np.savez(output/'source_000002.npz', identity='fixed', source=2,
             lower=np.array([0, 1]), rates=np.array([[1., 2.], [2., 1.]]))
    monkeypatch.setattr(runner, 'symmetry_sectors', lambda *args:
        (np.zeros(3, int), np.ones((1, 1), bool), dict(verified=True)))
    monkeypatch.setattr(sys, 'argv', ['acquire', '--case', str(case), '--model', str(model),
                                   '--output', str(output), '--maximum-new-sources', '0'])
    session={}
    runner.main(session=session)
    with np.load(output/'cascade.npz') as z:
        before={k:z[k] for k in z.files}
    cold=json.loads((output/'report.json').read_text())
    old_inventory=session['state']['inventory']
    old_frontier=session['state']['frontier_engine']
    def forbidden(*args, **kwargs):
        raise AssertionError('Completed acquisition state was rebuilt')
    monkeypatch.setattr(runner, 'reference_columns', forbidden)
    monkeypatch.setattr(runner, 'restore_pair_coverage', forbidden)
    monkeypatch.setattr(runner, 'symmetry_sectors', forbidden)
    runner.main(session=session)
    warm=json.loads((output/'report.json').read_text())
    assert not cold['reused_memory_session'] and warm['reused_memory_session']
    assert session['state']['inventory'] is old_inventory
    assert session['state']['frontier_engine'] is old_frontier
    assert warm['summary'] == cold['summary']
    with np.load(output/'cascade.npz') as z:
        for k,v in before.items(): np.testing.assert_array_equal(z[k], v)
    # Incomplete writes are not completed data and must not invalidate reuse.
    (output/'bare_parts/part_00000001.pending.npz').write_bytes(b'pending')
    runner.main(session=session)
    import shutil
    other=tmp_path/'other-output'
    shutil.copytree(output, other)
    original_argv=list(sys.argv)
    sys.argv[sys.argv.index('--output')+1]=str(other)
    with pytest.raises(ValueError, match='Changed in-memory'):
        runner.main(session=session)
    sys.argv[:]=original_argv
    # A changed completed order file must force explicit reloading, even when
    # all previously propagated populations would happen to be unchanged.
    with (output/'bare_parts/part_00000000.npz').open('ab') as f: f.write(b'changed')
    with pytest.raises(ValueError, match='Changed in-memory'):
        runner.main(session=session)


def test_coverage_migration_accepts_only_qualified_predecessor_and_unchanged_physics():
    saved = {**DENSE_COVERAGE_PREDECESSOR, 'field.npz': 'unchanged',
             'native_resonant_property.py': 'unchanged'}
    current = {**saved, 'cascade_pair_inventory.py': 'new-coverage',
               'run_sparse_cascade.py': 'new-driver'}
    assert not validate_cache_provenance(saved, saved)
    assert validate_cache_provenance(saved, current, True)
    with pytest.raises(ValueError, match='Changed sparse cache'):
        validate_cache_provenance(saved, current)
    for changed in ({**current, 'field.npz': 'changed'},
                    {**current, 'native_resonant_property.py': 'changed'},
                    {k: v for k, v in current.items() if k != 'field.npz'}):
        with pytest.raises(ValueError, match='Changed sparse cache'):
            validate_cache_provenance(saved, changed, True)
    with pytest.raises(ValueError, match='Changed sparse cache'):
        validate_cache_provenance({**saved, 'run_sparse_cascade.py': 'unqualified'}, current, True)


def test_sparse_coverage_matches_dense_counts_and_missing_pairs_across_resume():
    rng = np.random.default_rng(813)
    n = 19
    raw = rng.normal(size=(n, n))
    raw[rng.random((n, n)) < .8] = 0
    raw[np.arange(n), np.arange(n)] = 1
    columns = csc_matrix(raw)
    energies = rng.integers(0, 8, n).astype(float)
    sectors = rng.integers(0, 3, n)
    allowed = np.array([[True, False, True], [False, True, False], [True, False, False]])
    dense = ~allowed[sectors[:, None], sectors[None, :]]
    sparse = SparsePairCoverage(sectors, allowed)
    a = CanonicalPairInventory(columns, energies, sectors, allowed)
    b = CanonicalPairInventory(columns, energies, sectors, allowed)
    pairs = rng.integers(0, n, (240, 2))  # Duplicates, reversed pairs and forbidden pairs.
    journal = []
    for chunk in np.array_split(pairs, 9):
        journal.append(chunk.copy())
        assert a.mark_known(chunk, dense) == b.mark_known(chunk, sparse)
        assert b.mark_known(chunk[:, ::-1], sparse) == 0
        np.testing.assert_array_equal(a.counts, b.counts)
        for source in range(n):
            np.testing.assert_array_equal(sparse.known(np.arange(n), source), dense[:, source])
            targets, ids = a.supports(source)
            ii, jj = np.nonzero(~dense[np.ix_(targets, ids)])
            expected = sorted({tuple(sorted((int(targets[i]), int(ids[j])))) for i, j in zip(ii, jj)})
            assert b.counts[source] == len(expected)
            np.testing.assert_array_equal(sparse.missing_pairs(targets, ids), np.asarray(expected).reshape(-1, 2))
            for limit in (0, 1, 7, len(expected), len(expected)+1):
                np.testing.assert_array_equal(sparse.missing_prefix(targets, ids, limit),
                                              np.asarray(expected, dtype=np.int64).reshape(-1, 2)[:limit])
            np.testing.assert_array_equal(sparse.missing_prefix(targets[::-1], np.r_[ids, ids], 7),
                                          np.asarray(expected, dtype=np.int64).reshape(-1, 2)[:7])
            assert sparse.complete(targets, ids) == (len(expected) == 0)
    restored = SparsePairCoverage(sectors, allowed)
    c = CanonicalPairInventory(columns, energies, sectors, allowed)
    for chunk in journal:
        c.mark_known(chunk, restored)
    np.testing.assert_array_equal(c.counts, b.counts)
    assert restored.storage() == sparse.storage()
    batched = SparsePairCoverage(sectors, allowed)
    d = CanonicalPairInventory(columns, energies, sectors, allowed)
    restore_pair_coverage(d, batched, iter(journal), maximum_pending_pairs=23)
    np.testing.assert_array_equal(d.counts, b.counts)
    for source in range(n):
        np.testing.assert_array_equal(batched.rows[source], sparse.rows[source])


@pytest.mark.parametrize('limit', [-1, True, 1.5])
def test_sparse_pair_prefix_rejects_invalid_limit(limit):
    coverage=SparsePairCoverage(np.zeros(3, int), np.ones((1, 1), bool))
    with pytest.raises(ValueError, match='pair limit'):
        coverage.missing_prefix([0, 1], [1, 2], limit)


def test_sparse_zero_coverage_and_projection_preserve_rates_exactly():
    n = 7
    rng = np.random.default_rng(194)
    columns = csc_matrix(np.linalg.qr(rng.normal(size=(n, n)))[0])
    energies = np.arange(n, dtype=float)
    sparse = SparsePairCoverage(np.zeros(n, int), np.ones((1, 1), bool))
    pairs = np.array([(i, j) for i in range(n) for j in range(i, n)])
    cache = {(int(i), int(j)): rng.normal(size=(3, 6)) for i, j in pairs if (i+j) % 3}
    with pytest.raises(ValueError, match='Incomplete downward'):
        projected_rates(n-1, columns, energies, cache, sparse)
    sparse.add(pairs)  # Includes calculated zeros omitted from the property cache.
    for source in range(n):
        actual = projected_rates(source, columns, energies, cache, sparse)
        expected = projected_rates(source, columns, energies, cache, np.ones((n, n), bool))
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)


def test_sparse_projection_keeps_complex_hermitian_phase():
    rng=np.random.default_rng(17)
    raw=rng.normal(size=(6,4,4))+1j*rng.normal(size=(6,4,4))
    mu=(raw+raw.conj().transpose(0,2,1))/2
    columns,_=np.linalg.qr(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)))
    energies=np.array([0.,100.,210.,330.])
    # Stored native moment(i,j) is <j|mu|i>.
    cache={(i,j):np.stack((mu[:,j,i],np.zeros(6),np.zeros(6))) for i in range(4) for j in range(i,4)}
    lower,rates=projected_rates(3,csc_matrix(columns),energies,cache,np.ones((4,4),bool))
    exact=np.stack([columns.conj().T@m@columns for m in mu])[:,lower,3].T
    expected=EINSTEIN_PER_CM3_AU2*(energies[3]-energies[lower])[None,:]**3*np.sum(abs(exact.reshape(-1,2,3))**2,axis=2).T
    np.testing.assert_allclose(rates,expected,rtol=1e-12,atol=1e-14)


def test_unknown_allowed_pair_prevents_complete_column():
    finite=np.ones((3,3),bool);finite[0,2]=False
    with pytest.raises(ValueError,match='Incomplete downward'):
        projected_rates(2,csc_matrix(np.eye(3)),np.array([0.,1.,2.]),{},finite)


def test_field_loader_keeps_both_metric_derivatives(tmp_path):
    n=2;g1=np.full((n,)*3,.3);g2=np.full((n,)*4,.7)
    np.savez(tmp_path/'field.npz',frequencies_cm=np.array([100.,200.]),
        cubic_cm=np.zeros((n,)*3),semidiagonal_quartic_cm=np.zeros((n,)*4),
        metric_first_cm=g1,metric_second_cm=g2)
    field=load_field(tmp_path);scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    np.testing.assert_array_equal(field.metric_first_sonic,g1/scale)
    np.testing.assert_array_equal(field.metric_second_sonic,g2/scale)


def test_known_zero_orders_can_be_omitted_only_with_coverage():
    lower,rates=projected_rates(2,csc_matrix(np.eye(3)),np.array([0.,1.,2.]),{},np.ones((3,3),bool))
    np.testing.assert_array_equal(lower,[0,1]);np.testing.assert_array_equal(rates,np.zeros((2,2)))


def test_dark_terminal_energy_is_distinct_from_unacquired_frontier():
    energies=np.array([0.,1.,2.]);initial=np.array([0.,0.,1.]);edges=np.arange(4.)
    known={2:(np.array([1]),np.array([[1.],[2.]])),1:(np.array([0]),np.zeros((2,1)))}
    dark=propagate(energies,initial,known,edges)
    unknown=propagate(energies,initial,{2:known[2]},edges)
    np.testing.assert_array_equal(dark['frontier'],np.zeros((2,3)))
    np.testing.assert_array_equal(unknown['frontier'][:,1],np.ones(2))
    assert all(r['known_terminal_energy_cm']==1. for r in dark['summary'])
    assert all(r['energy_conservation_error_cm']==0. for r in dark['summary'])


def test_stage_pair_cap_does_not_starve_high_priority_large_column():
    from cascade_acquisition_budget import select_source, budgeted_pairs
    # The costly source has the larger frontier-per-pair priority, but does
    # not fit in one stage. Former all-or-nothing eligibility skipped it.
    frontier = np.array([.15, 1e-8, .001])
    counts = np.array([971509, 1, 0])
    assert select_source(frontier, {2: None}, counts, 600000) == (0, 971509)
    first = budgeted_pairs(list(range(971509)), 600000)
    assert len(first) == 600000
    counts[0] -= len(first)
    assert select_source(frontier, {2: None}, counts, 600000) == (0, 371509)
    assert select_source(frontier, {}, counts, 0) == (2, 0)
    assert select_source(frontier, {2: None}, counts, 0) is None


def test_scheduling_frontier_matches_full_replay_with_dark_and_unknown_rows():
    from cascade_frontier_only import FrontierOnlyPropagation
    energies = np.array([0., 1., 2., 2., 4.])
    initial = np.array([0., 0., 0., .1, .9])
    edges = np.arange(6.)
    known = {4: (np.array([0, 1, 2, 3]),
                 np.array([[1., 2., 3., 4.], [4., 3., 2., 1.]])),
             1: (np.array([0]), np.zeros((2, 1)))}
    engine = FrontierOnlyPropagation(energies, initial, known)
    for source in [None, 2, 3]:
        if source is not None:
            row = (np.array([0, 1]), np.array([[3., 1.], [1., 3.]]))
            known[source] = row
            engine.add(source, *row)
        frontier, visits = engine.propagate()
        full = propagate(energies, initial, known, edges)
        np.testing.assert_array_equal(frontier, full['frontier'])
        np.testing.assert_array_equal(visits, full['visits'])


@pytest.mark.parametrize('chunk_size', [1, 7, 1000])
def test_indexed_projection_matches_complex_coherent_reference(chunk_size):
    from cascade_moment_index import SparseMomentIndex
    rng = np.random.default_rng(821)
    n = 13
    columns = csc_matrix(np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))[0])
    energies = np.arange(n)*101.
    pairs = np.array([(i,j) for i in range(n) for j in range(i,n)])
    orders = rng.normal(size=(len(pairs),3,6))+1j*rng.normal(size=(len(pairs),3,6))
    orders[::3] = 0
    orders[1::7,1] = -orders[1::7,0]
    orders[1::7,2] = 0  # Exact cancellation before intensities are formed.
    cache = {tuple(pair):value for pair,value in zip(pairs,orders)}
    index = SparseMomentIndex(n)
    for start in range(0,len(pairs),chunk_size):
        index.add(pairs[start:start+chunk_size],orders[start:start+chunk_size])
    finite = np.ones((n,n),bool)
    for source in range(n):
        lower, expected = projected_rates(source,columns,energies,cache,finite)
        actual_lower, actual = projected_rates(source,columns,energies,cache,finite,index)
        np.testing.assert_array_equal(actual_lower,lower)
        np.testing.assert_allclose(actual,expected,rtol=2e-13,atol=1e-14)
    finite[0,n-1] = False
    with pytest.raises(ValueError,match='Incomplete downward'):
        projected_rates(n-1,columns,energies,cache,finite,index)


def test_indexed_full_replay_preserves_saved_probabilities(tmp_path,monkeypatch):
    import json
    import run_sparse_cascade as runner
    import verify_sparse_cascade as verifier
    case,model,output=(tmp_path/x for x in ('case','model','output'))
    for p in (case,model,output/'bare_parts'):p.mkdir(parents=True)
    for name in ('field','dipole'):np.savez(case/(name+'.npz'),marker=1)
    e=np.array([0.,100.,220.]);columns=csc_matrix(np.eye(3))
    np.savez(model/'reference.npz',states=np.array([[0],[1],[2]]),energies_cm=e,identity='fixed',block_count=0)
    np.savez(model/'preparation.npz',initial_population=np.array([0.,0.,1.]),frequency_edges_cm=np.arange(0.,301.,10.))
    pairs=np.array([(i,j) for i in range(3) for j in range(i,3)])
    orders=np.ones((len(pairs),3,6))*.2
    np.savez(output/'bare_parts/part_00000000.npz',identity='fixed',pairs=pairs,orders=orders)
    cache={tuple(pair):v for pair,v in zip(pairs,orders)}
    for source in (1,2):
        lower,rates=projected_rates(source,columns,e,cache,np.ones((3,3),bool))
        np.savez(output/f'source_{source:06d}.npz',identity='fixed',source=source,lower=lower,rates=rates)
    sectors=lambda *args:(np.zeros(3,int),np.ones((1,1),bool),dict(verified=True))
    monkeypatch.setattr(runner,'symmetry_sectors',sectors)
    monkeypatch.setattr(verifier,'symmetry_sectors',sectors)
    argv=['acquire','--case',str(case),'--model',str(model),'--output',str(output)]
    monkeypatch.setattr(sys,'argv',argv+['--maximum-new-sources','0'])
    runner.main()
    monkeypatch.setattr(sys,'argv',argv)
    verifier.main()
    result=json.loads((output/'verification.json').read_text())
    assert result['verified'] and result['verified_sources']==2
    assert result['rectangular_projection_controls']==[1,2]
    np.testing.assert_allclose(result['maximum_rate_replay_relative_L1'],0.,atol=1e-15)


def test_provenance_accepts_only_same_file_aliases_with_unchanged_hashes(tmp_path):
    real=tmp_path/'real';real.mkdir()
    alias=tmp_path/'alias';alias.symlink_to(real,target_is_directory=True)
    field=real/'field.npz';field.write_bytes(b'fixed')
    saved={str(alias/'field.npz'):'same'};current={str(field):'same'}
    assert not validate_cache_provenance(saved,current)
    with pytest.raises(ValueError,match='Changed sparse cache'):
        validate_cache_provenance(saved,{str(field):'changed'})
    other=real/'other.npz';other.write_bytes(b'fixed')
    with pytest.raises(ValueError,match='Changed sparse cache'):
        validate_cache_provenance(saved,{str(other):'same'})
    with pytest.raises(ValueError,match='Conflicting'):
        validate_cache_provenance({**saved,str(field):'different'},current)


@pytest.mark.parametrize('limit',[1,7,64])
def test_bounded_verification_coverage_matches_single_batch_with_duplicates(limit):
    rng=np.random.default_rng(930)
    sectors=np.arange(23)%3;allowed=np.eye(3,dtype=bool)
    pairs=rng.integers(0,23,(137,2))
    batches=[pairs[:31],pairs[11:72,::-1],np.empty((0,2),int),pairs[72:]]
    expected=SparsePairCoverage(sectors,allowed)
    count=len(expected.add(np.concatenate(batches)))
    actual=SparsePairCoverage(sectors,allowed)
    assert restore_pair_coverage(None,actual,iter(batches),limit)==count
    for old,new in zip(expected.rows,actual.rows):np.testing.assert_array_equal(new,old)
    assert restore_pair_coverage(None,actual,iter(batches),limit)==0
