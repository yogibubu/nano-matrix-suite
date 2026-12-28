"""One-pass sparse restoration preserves implicit zeros and canonical counts."""
from pathlib import Path
import sys
import numpy as np
import pytest
from scipy.sparse import csc_matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
import cascade_pair_inventory as module
from cascade_pair_inventory import CanonicalPairInventory,SparsePairCoverage,restore_pair_coverage
from cascade_degree_coverage import pt2_d3_selection


@pytest.mark.parametrize('limit',[1,7,64])
def test_restore_merges_each_row_once_and_preserves_existing_counts(monkeypatch,limit):
    rng=np.random.default_rng(411)
    states=np.array([[3,0,0],[0,3,0],[1,1,1],[1,0,0],[0,1,0],[0,0,0]])
    selection=pt2_d3_selection(states);n=len(states)
    sectors=np.array([0,0,1,0,1,0]);allowed=np.array([[True,False],[False,True]])
    columns=csc_matrix(rng.normal(size=(n,n)));energies=np.array([3.,3.,4.,1.,1.,0.])
    expected=SparsePairCoverage(sectors,allowed,selection);actual=SparsePairCoverage(sectors,allowed,selection)
    a=CanonicalPairInventory(columns,energies,sectors,allowed,selection)
    b=CanonicalPairInventory(columns,energies,sectors,allowed,selection)
    seed=np.array([[0,3],[1,1],[3,0],[2,4]])
    a.mark_known(seed,expected);b.mark_known(seed,actual)
    pairs=rng.integers(0,n,(217,2));batches=[pairs[:53],pairs[13:112,::-1],np.empty((0,2),int),pairs[112:]]
    count=sum(a.mark_known(chunk,expected) for chunk in batches)
    calls=[];original=module._merge_sorted_unique
    def counted(left,right):
        calls.append(len(left));return original(left,right)
    monkeypatch.setattr(module,'_merge_sorted_unique',counted)
    monkeypatch.setattr(np,'union1d',lambda *a,**k:pytest.fail('Growing rows must not be re-sorted'))
    added=restore_pair_coverage(b,actual,iter(batches),limit)
    assert isinstance(added,int)
    assert added==count
    assert len(calls)<=n
    for x,y in zip(actual.rows,expected.rows):np.testing.assert_array_equal(x,y)
    np.testing.assert_array_equal(a.counts,b.counts)
    assert restore_pair_coverage(b,actual,iter(batches),limit)==0
    np.testing.assert_array_equal(a.counts,b.counts)


def test_invalid_journal_does_not_partially_replace_rows():
    coverage=SparsePairCoverage(np.zeros(5,int),np.ones((1,1),bool))
    coverage.add([[0,1]])
    before=[row.copy() for row in coverage.rows]
    with pytest.raises(ValueError,match='outside'):
        restore_pair_coverage(None,coverage,iter([np.array([[2,3]]),np.array([[-1,4]])]))
    for x,y in zip(coverage.rows,before):np.testing.assert_array_equal(x,y)


def test_empty_journal_and_incremental_sorted_merge():
    coverage=SparsePairCoverage(np.zeros(5,int),np.ones((1,1),bool))
    assert restore_pair_coverage(None,coverage,iter([]))==0
    assert len(coverage.add([[4,1],[2,1],[1,1],[1,4]]))==3
    assert len(coverage.add([[0,1],[1,3],[4,1]]))==2
    np.testing.assert_array_equal(coverage.rows[1],np.arange(5))
