"""Direct reference assembly preserves complex block and overlap semantics."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
from verify_cascade_probabilities import reference_columns,_reference_columns_legacy


@pytest.mark.parametrize('overlap',[False,True])
def test_complex_coefficients_identity_and_zero_block_diagonals(overlap):
    reference=dict(states=np.zeros((8,2),int),block_count=2,
        indices_0=np.array([5,2]),c_0=np.array([[0,1j],[1e-12,3e-13j]]),
        indices_1=np.array([2,6]) if overlap else np.array([3,6]),
        c_1=np.array([[.6,.8j],[.8j,.6]]))
    actual=reference_columns(reference)
    expected=np.eye(8,dtype=complex)
    expected[np.ix_([5,2],[5,2])]=np.array([[0,1j],[1e-12,0]])
    ix=[2,6] if overlap else [3,6]
    expected[np.ix_(ix,ix)]=reference['c_1']
    np.testing.assert_array_equal(actual.toarray(),expected)
    previous=_reference_columns_legacy(reference)
    for a,b in [(actual.indptr,previous.indptr),(actual.indices,previous.indices),(actual.data,previous.data)]:
        np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize('n',[0,1,11])
def test_no_blocks_preserve_implicit_singletons(n):
    actual=reference_columns(dict(states=np.zeros((n,2),int),block_count=0))
    np.testing.assert_array_equal(actual.toarray(),np.eye(n))


def test_reordered_disjoint_blocks_and_empty_block_have_identical_projection():
    rng=np.random.default_rng(91);n=17
    blocks=[np.array([11,2,7]),np.array([0,15]),np.array([],int)]
    reference=dict(states=np.zeros((n,2),int),block_count=3)
    for k,ix in enumerate(blocks):
        reference[f'indices_{k}']=ix
        reference[f'c_{k}']=rng.normal(size=(len(ix),)*2)+1j*rng.normal(size=(len(ix),)*2)
    actual=reference_columns(reference);previous=_reference_columns_legacy(reference)
    moment=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n));moment+=moment.conj().T
    for source in range(n):
        before=previous.conj().T@(moment@previous[:,source].toarray().ravel())
        after=actual.conj().T@(moment@actual[:,source].toarray().ravel())
        np.testing.assert_array_equal(after,before)
