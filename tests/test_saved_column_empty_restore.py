"""Empty or already restored column sets must not rebuild the moment journal."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
import continue_supported_cascade as api


def directories(tmp_path):
    paths = [tmp_path/name for name in ('archive', 'journal', 'output')]
    for p in paths:
        p.mkdir()
    return paths


@pytest.mark.parametrize('already_saved', [False, True])
def test_no_pending_columns_never_reads_reference_or_journal(tmp_path, monkeypatch, already_saved):
    archive, journal, output = directories(tmp_path)
    if already_saved:
        np.savez(archive/'source_000001.npz', identity='old', source=1)
        (output/'source_000001.npz').write_bytes(b'existing validated source')
    (journal/'part_00000000.npz').write_bytes(b'must not be opened')
    def forbidden(*args, **kwargs):
        pytest.fail('No source requires a sparse moment index or mixing columns')
    monkeypatch.setattr(api, 'reference_columns', forbidden)
    # An empty reference also proves no states or mixing arrays are requested.
    assert api.reproject_saved_columns({}, {'identity':'old'}, archive, journal,
                                      output, None, None) == 0


def test_source_identity_is_still_checked_when_target_exists(tmp_path):
    archive, journal, output = directories(tmp_path)
    np.savez(archive/'source_000001.npz', identity='wrong', source=1)
    (output/'source_000001.npz').touch()
    with pytest.raises(ValueError, match='Old source identity'):
        api.reproject_saved_columns({}, {'identity':'old'}, archive, journal, output, None, None)


@pytest.mark.parametrize('complete', [False, True])
def test_pending_column_requires_complete_coverage_and_keeps_rates(tmp_path, monkeypatch, complete):
    from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2
    from cascade_pair_inventory import SparsePairCoverage
    def forbidden(*args, **kwargs):
        pytest.fail('Restoration must merge each neighbour row once')
    monkeypatch.setattr(SparsePairCoverage, 'add', forbidden)
    archive, journal, output = directories(tmp_path)
    np.savez(archive/'source_000001.npz', identity='old', source=1)
    ref=dict(states=np.array([[0],[1]]), identity='new', energies_cm=np.array([0.,1000.]), block_count=0)
    orders=np.array([[[.1,.2,.3,.4,.5,.6],[-.02,.01,.03,-.02,.01,.03]]], complex)
    if complete:
        np.savez(journal/'part_00000000.npz',identity='new',pairs=[[0,1]],orders=orders)
    restored=api.reproject_saved_columns(ref, {'identity':'old'}, archive, journal,
                                        output, np.zeros(2,int), np.ones((1,1),bool))
    assert restored == int(complete)
    target=output/'source_000001.npz'
    assert target.exists() == complete
    if complete:
        with np.load(target) as z:
            np.testing.assert_array_equal(z['lower'], [0])
            moment=orders.sum(axis=1)[0].reshape(2,3)
            expected=EINSTEIN_PER_CM3_AU2*1000.**3*np.sum(abs(moment)**2,axis=1)[:,None]
            np.testing.assert_allclose(z['rates'],expected,atol=1e-14,rtol=1e-14)
