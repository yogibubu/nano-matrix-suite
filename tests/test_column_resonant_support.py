"""Compare the full column preflight with independent explicit path screening."""
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
from audit_column_resonant_support import collect, column_support
from matrix_trinity.native_resonant_property import NativeResonantProperty, _field_value
from matrix_trinity.reduced_resonant_transitions import PairReducedField


def test_column_audit_agrees_with_unbounded_direct_numerators(tmp_path):
    w = np.array([200., 201., 387.])
    rng = np.random.default_rng(12)
    f3 = np.zeros((3,)*3)
    f4 = np.zeros((3,)*4)
    for ix in product(range(3), repeat=3):
        if ix == tuple(sorted(ix)):
            f3[ix] = rng.normal()*5.
        else:
            f3[ix] = f3[tuple(sorted(ix))]
    for ix in product(range(3), repeat=4):
        if ix == tuple(sorted(ix)):
            f4[ix] = rng.normal()*2.
        else:
            f4[ix] = f4[tuple(sorted(ix))]
    left = np.array([[2,0,0], [0,2,0], [1,0,2]], np.int64)
    right = np.array([[0,0,1], [1,1,1], [0,0,3], [0,1,0]], np.int64)
    known = set(map(tuple, np.r_[left, right]))
    d1 = np.array([[1., 0., -1.]])
    provider = NativeResonantProperty(
        PairReducedField(w, f3, f4, np.zeros_like(f3), np.zeros_like(f4),
                         {n:{n} for n in known}), d1,
        np.zeros((1,3,3)), np.zeros((1,3,3,3)), support_wave_limit=.3)
    cache = provider._field_cache()
    expected = {}
    for a, b in [(left, right), (right, left)]:
        for n, endpoint, mode, sign in product(a, b, (0, 2), (-1, 1)):
            m = endpoint.copy()
            m[mode] += sign
            if min(m)<0 or tuple(m) in known:
                continue
            change = m-n
            if change.sum()%2 or abs(change).sum()>6:
                continue
            count = np.zeros(1, np.int64)
            h,v,r = [_field_value(k,n,change,provider.data,count,10**9,cache)
                     for k in (1,8,9)]
            numerator = h+v-r
            gap = -w@change.astype(float)
            if abs(numerator)>1e-12 and (abs(gap)<=provider.data.tolerance
                                         or abs(numerator)>.3*abs(gap)):
                expected[tuple(sorted((tuple(n),tuple(m))))] = True
    assert len(expected)>2
    for workers, output in [(2, tmp_path), (1, None), (1, tmp_path)]:
        records, visits, checked = collect(provider,left,right,workers,output,chunk=1)
        keys = {tuple(sorted(tuple(n) for n in row['occupations'])) for row in records}
        assert keys == expected.keys()
        assert visits >= checked >= len(keys)


def test_column_support_follows_saved_eigenvector_cutoff():
    states = np.eye(5,dtype=np.int64)
    ref=dict(states=states,energies_cm=np.array([20,15,30,5,10]),block_count=2,
        indices_0=np.array([1,2]), c_0=np.array([[1.,1e-13],[0.,1.]]),
        indices_1=np.array([0,3]), c_1=np.array([[.8,-.6],[.6,.8]]))
    left,right=column_support(ref,0)
    np.testing.assert_array_equal(left,states[[0,3]])
    assert set(map(tuple,right))==set(map(tuple,states[[0,1,3,4]]))
