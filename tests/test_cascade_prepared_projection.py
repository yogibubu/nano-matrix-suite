"""Prepared sparse projections against independent SciPy block contractions."""
from pathlib import Path
import sys
import numpy as np
import pytest
from scipy.sparse import csc_matrix

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
from cascade_moment_index import PreparedCascadeProjection


@pytest.mark.parametrize('seed', [27, 38, 93])
def test_activation_supports_and_complex_lower_amplitudes(seed):
    rng = np.random.default_rng(seed)
    n = 39
    raw = rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    raw[rng.random((n,n)) < .83] = 0
    raw[7] = 0  # A bare state absent from every reference support.
    columns = csc_matrix(raw)
    energies = rng.integers(0, 9, n).astype(float)
    projection = PreparedCascadeProjection(columns, energies)
    contracted = rng.normal(size=(n,6))+1j*rng.normal(size=(n,6))
    for source in range(n):
        lower = np.flatnonzero(energies < energies[source])
        sub = columns[:,lower]
        targets = np.unique(sub.indices)
        np.testing.assert_array_equal(projection.targets(source), targets)
        expected = sub[targets,:].conj().T@contracted[targets]
        # Independently implemented complex contractions may accumulate in
        # different orders. Bound only floating-point roundoff, per component.
        operations=8*int(np.max(np.diff(sub.indptr),initial=0))
        unit=np.finfo(float).eps
        gamma=operations*unit/(1-operations*unit)
        bound=gamma*(abs(sub[targets,:]).T@abs(contracted[targets]))
        assert np.all(abs(projection.amplitudes(lower,contracted)-expected)<=bound)


def test_unsorted_reference_is_rejected():
    columns = csc_matrix((np.array([1.,2.]),np.array([1,0]),np.array([0,2,2])),shape=(2,2))
    with pytest.raises(ValueError,match='Sorted CSC'):
        PreparedCascadeProjection(columns,np.array([0.,1.]))
