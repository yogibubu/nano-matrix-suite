"""Bitwise primitive-packing equivalence, including collisions and sparse fields."""
from pathlib import Path

import numpy as np
import pytest

from matrix_trinity.native_resonant_property import _pack
from matrix_trinity.reduced_resonant_transitions import PairReducedField, PairReducedProperty

# Freeze the historical structure as well as the packing arithmetic. Importing
# today's private namedtuple would couple the reference to the new layout.
from collections import namedtuple
_old_fields='omega shifts hashes weights offsets terms modes annih creation coefficients mask_states mask_hashes mask_offsets mask_targets tolerance include_electrical'
LegacyData=namedtuple('LegacyPackingData',_old_fields)
_source=(Path(__file__).resolve().parents[1]/'docs/reports/native_property_packing_20261028/legacy_pack.py').read_text()
_namespace={'LegacyData':LegacyData}
exec(_source.replace('from matrix_trinity.native_resonant_property import _Data','_Data=LegacyData'),_namespace)
legacy_pack=_namespace['_pack']


def legacy_layout(data):
    coefficients=np.concatenate((np.repeat(data.hamiltonian_coefficients[:,None],data.coefficients.shape[1],axis=1),data.coefficients))
    return LegacyData(*(coefficients if name=='coefficients' else getattr(data,name) for name in LegacyData._fields))


@pytest.mark.parametrize('metric,momentum', [(False, False), (True, False), (True, True)])
def test_packed_primitives_bitwise_equal(metric, momentum):
    rng = np.random.default_rng(413)
    n = 4
    omega = np.array([733., 1109., 1703., 2497.])
    tensors = [rng.normal(size=(n,)*rank) for rank in (3, 4, 3, 4)]
    if not metric:
        tensors[2].fill(0); tensors[3].fill(0)
    exclusions = {(1, 0, 0, 0): [(0, 2, 0, 0)], (0, 2, 0, 0): [(1, 0, 0, 0)]}
    field = PairReducedField(omega, *tensors, exclusions)
    arrays = [rng.normal(size=(3,)+(n,)*rank) for rank in (1, 2, 3)]
    arrays[2][abs(arrays[2]) < .7] = 0
    reduced = PairReducedProperty(field, *arrays, momentum=momentum)
    expected, actual = legacy_pack(reduced), legacy_layout(_pack(reduced))
    for name, before, after in zip(actual._fields, expected, actual):
        if name == 'mask_targets':
            # Only the representation of partner membership changes; compare
            # every original partner after the specified lexicographic sort.
            before=np.concatenate([np.array(sorted(map(tuple,before[lo:hi])),dtype=np.int64).reshape(-1,n)
                for lo,hi in zip(expected.mask_offsets[:-1],expected.mask_offsets[1:])])
        np.testing.assert_array_equal(after, before, err_msg=name)
        if isinstance(before, np.ndarray):
            assert after.dtype == (np.dtype({'shifts':np.int8,'modes':np.int16,'annih':np.uint8,'creation':np.uint8}.get(name,before.dtype)))
            assert after.flags.c_contiguous


@pytest.mark.parametrize('modes,nonzero', [(1, False), (1, True), (5, False)])
def test_empty_and_narrow_packing(modes, nonzero):
    tensors = [np.zeros((modes,)*rank) for rank in (3, 4, 3, 4)]
    if nonzero:
        tensors[0].flat[0] = 1
    field = PairReducedField(np.arange(modes)+1000., *tensors, {})
    reduced = PairReducedProperty(field, *(np.zeros((2,)+(modes,)*rank) for rank in (1, 2, 3)))
    for before, after in zip(legacy_pack(reduced), legacy_layout(_pack(reduced))):
        np.testing.assert_array_equal(after, before)


@pytest.mark.parametrize('n',[3,12])
def test_colliding_hashes_preserve_stable_group_order(monkeypatch,n):
    class Ones:
        def integers(self, low, high, *, size, dtype):
            return np.ones(size, dtype=dtype)
    monkeypatch.setattr(np.random, 'default_rng', lambda seed: Ones())
    field = PairReducedField(np.arange(n)+1000., np.ones((n,)*3), np.ones((n,)*4),
                             np.zeros((n,)*3), np.zeros((n,)*4), {})
    reduced = PairReducedProperty(field, *(np.ones((2,)+(n,)*rank) for rank in (1, 2, 3)))
    for before, after in zip(legacy_pack(reduced), legacy_layout(_pack(reduced))):
        np.testing.assert_array_equal(after, before)


@pytest.mark.parametrize('workers', [1, 2])
def test_tiled_mixed_moments_preserve_complex_interference(workers):
    from matrix_trinity.native_resonant_property import NativeResonantProperty
    from tests.test_trinity_reduced_transition_polynomials import _case
    rng, tensors, _, raw = _case(2, True)
    arrays = tuple(rng.normal(size=(2,)+(2,)*rank) for rank in (1, 2, 3))
    provider = NativeResonantProperty(PairReducedField(*tensors, {}), *arrays)
    initial, final = np.array(raw.states[:3]), np.array(raw.states[3:11])
    ci = np.array([.5+.3j, 0, 1e-18])
    cf = rng.normal(size=len(final))+1j*rng.normal(size=len(final))
    expected = np.zeros((3, 2), complex)
    for n, a in zip(initial, ci):
        for f, b in zip(final, cf):
            expected += a*b.conjugate()*provider.moments(n[None], f[None])[0]
    provider._moment_cache.clear(); provider._moment_cache_size = 0
    actual = provider.contract_moments(initial, final, ci, cf, batch_size=3, workers=workers)
    np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=3e-12)
    assert provider.last_work.shape == (1,)
    np.testing.assert_array_equal(provider.contract_moments(initial, final, ci*0, cf), 0)
    with pytest.raises(ValueError, match='positive integer'):
        provider.contract_moments(initial, final, ci, cf, batch_size=0)
    with pytest.raises(ValueError, match='finite mixing'):
        provider.contract_moments(initial, final, ci[:-1], cf)


@pytest.mark.parametrize('distance', [2, 4, 6])
def test_native_cubic_candidates_match_full_support_scan(distance):
    from matrix_trinity.native_resonant_property import _cubic_join_groups, _find
    n = 6
    rng = np.random.default_rng(41)
    field = PairReducedField(np.arange(n)*143.+1000, rng.normal(size=(n,)*3),
                             np.zeros((n,)*4), np.zeros((n,)*3), np.zeros((n,)*4), {})
    reduced = PairReducedProperty(field, *(np.zeros((1,)+(n,)*r) for r in (1, 2, 3)))
    data = _pack(reduced)
    for _ in range(12):
        shift = np.zeros(n, np.int64)
        # Repeated and opposite signs also exercise lower net degrees.
        for mode in rng.choice(n, distance, replace=True):
            shift[mode] += rng.choice([-1, 1])
        if np.abs(shift).sum() not in (2, 4, 6):
            continue
        expected = np.array([g for g in range(data.offsets[1])
                             if _find(0, shift-data.shifts[g], data) >= 0], np.int64)
        np.testing.assert_array_equal(_cubic_join_groups(shift, data), expected)


def test_difference_lookup_checks_full_shift_under_collisions(monkeypatch):
    from matrix_trinity.native_resonant_property import _find, _find_difference, _hash
    class Ones:
        def integers(self, low, high, *, size, dtype):
            return np.ones(size, dtype=dtype)
    monkeypatch.setattr(np.random, 'default_rng', lambda seed: Ones())
    n = 4
    field = PairReducedField(np.arange(n)+1000., np.ones((n,)*3), np.ones((n,)*4),
                             np.zeros((n,)*3), np.zeros((n,)*4), {})
    data = _pack(PairReducedProperty(field, *(np.ones((1,)+(n,)*r) for r in (1, 2, 3))))
    total = np.array([1, -1, 0, 0], np.int64)
    for kind in (0, 1, 2, 3, 4):
        for part in data.shifts[::11]:
            difference = total-part
            code = np.uint64(_hash(difference, data.weights))
            assert _find_difference(kind, total, part, code, data) == _find(kind, difference, data)


@pytest.mark.parametrize('collisions', [False, True])
def test_smaller_factor_joins_preserve_original_support_order(monkeypatch,collisions):
    from matrix_trinity.native_resonant_property import NativeResonantProperty, _product_groups, _find
    rng=np.random.default_rng(724)
    n=5
    tensors=[rng.normal(size=(n,)*rank) for rank in (3,4,3,4)]
    arrays=[rng.normal(size=(2,)+(n,)*rank) for rank in (1,2,3)]
    if collisions:
        class Ones:
            def integers(self,low,high,*,size,dtype):return np.ones(size,dtype=dtype)
        monkeypatch.setattr(np.random,'default_rng',lambda seed:Ones())
    native=NativeResonantProperty(PairReducedField(np.arange(n)*191.+1000.,*tensors,{}),*arrays)
    data=native.data;memo=native._field_cache()
    assert data.offsets[2]-data.offsets[1]>data.offsets[3]-data.offsets[2]
    for support in (0,1):
        for other in (0,2,3,4):
            for _ in range(6):
                # Construct reachable shifts, also exercising cancellations.
                a=rng.integers(data.offsets[support],data.offsets[support+1])
                b=rng.integers(data.offsets[other],data.offsets[other+1])
                shift=data.shifts[a]+data.shifts[b]
                expected=np.array([g for g in range(data.offsets[support],data.offsets[support+1])
                    if _find(other,shift-data.shifts[g],data)>=0],np.int64)
                actual=_product_groups(support,other,shift,data,memo)
                np.testing.assert_array_equal(actual,expected)
                np.testing.assert_array_equal(_product_groups(support,other,shift,data,memo),expected)


def test_sandwich_candidates_match_original_nested_order():
    from matrix_trinity.native_resonant_property import NativeResonantProperty, _sandwich_groups, _find
    rng=np.random.default_rng(921);n=4
    field=PairReducedField(np.arange(n)*133.+1000.,rng.normal(size=(n,)*3),np.zeros((n,)*4),np.zeros((n,)*3),np.zeros((n,)*4),{})
    native=NativeResonantProperty(field,*(rng.normal(size=(2,)+(n,)*r) for r in (1,2,3)))
    data=native.data;memo=native._field_cache();width=data.offsets[3]-data.offsets[2]
    for distance in (3,5,7):
        for _ in range(5):
            shift=np.zeros(n,np.int64)
            for mode in rng.choice(n,distance):shift[mode]+=1
            expected=[]
            for left in range(data.offsets[1]):
                for linear in range(data.offsets[2],data.offsets[3]):
                    if _find(0,shift-data.shifts[left]-data.shifts[linear],data)>=0:
                        expected.append(left*width+linear-data.offsets[2])
            np.testing.assert_array_equal(_sandwich_groups(shift,data,memo),np.array(expected,np.int64))


@pytest.mark.parametrize('collisions',[False,True])
def test_binary_resonance_membership_matches_direct_partner_sets(monkeypatch,collisions):
    from itertools import product
    from matrix_trinity.native_resonant_property import _internal
    rng=np.random.default_rng(553);n=4
    states=list(product(range(3),repeat=n));edges={state:set() for state in states[:37]}
    for source in list(edges):
        for index in rng.choice(len(states),17,replace=False):
            target=states[index];edges[source].add(target);edges.setdefault(target,set()).add(source)
    if collisions:
        class Ones:
            def integers(self,low,high,*,size,dtype):return np.ones(size,dtype=dtype)
        monkeypatch.setattr(np.random,'default_rng',lambda seed:Ones())
    field=PairReducedField(np.arange(n)+1000.,*(np.zeros((n,)*r) for r in (3,4,3,4)),edges)
    data=_pack(PairReducedProperty(field,*(np.zeros((1,)+(n,)*r) for r in (1,2,3))))
    for source in states[::3]:
        for target in states[::2]+[(4,0,0,0)]:
            expected=source==target or target in edges.get(source,())
            assert _internal(np.array(source),np.array(target)-source,data)==expected


@pytest.mark.parametrize('modes,full_rank',[(7,True),(137,True),(137,False)])
def test_early_parity_basis_matches_exhaustive_in_arbitrary_bit_width(modes,full_rank):
    from matrix_trinity.native_resonant_property import _hamiltonian_parity_basis,_packed_parities
    from matrix_trinity.reduced_resonant_transitions import _gf2_basis
    rng=np.random.default_rng(113)
    shifts=rng.integers(-4,5,(400,modes),dtype=np.int64)
    if not full_rank:shifts[:,modes//2:]=0
    np.testing.assert_array_equal(_hamiltonian_parity_basis(shifts),_gf2_basis(_packed_parities(shifts)))


def test_full_parity_rank_stops_consuming_later_groups(monkeypatch):
    import matrix_trinity.native_resonant_property as native
    def masks(shifts):
        yield 1
        yield 2
        yield 4
        raise AssertionError('Full binary space was already spanned')
    monkeypatch.setattr(native,'_packed_parities',masks)
    assert native._hamiltonian_parity_basis(np.eye(3,dtype=int))==(4,2,1)


def test_compact_shift_storage_rejects_out_of_rank_values():
    field=PairReducedField(np.array([1000.]),np.ones((1,)*3),np.zeros((1,)*4),np.zeros((1,)*3),np.zeros((1,)*4),{})
    reduced=PairReducedProperty(field,*(np.ones((1,)+(1,)*r) for r in (1,2,3)))
    table=field.base['c'];table[(5,)]=next(iter(table.values()))
    with pytest.raises(ValueError,match='rank-four'):_pack(reduced)


def test_byte_shifts_preserve_mode_indices_above_127():
    from types import SimpleNamespace
    from matrix_trinity.native_resonant_property import _find,_bare
    n=137;zero=bytes(n)
    cubic=bytearray(n);cubic[136]=3;cubic=bytes(cubic)
    linear=bytearray(n);linear[136]=1;linear=bytes(linear)
    field=SimpleNamespace(frequencies=np.arange(n)+1000.,base={'c':{cubic:{(cubic,zero):1.25}},'h':{}},exclusions={},tolerance=1e-6)
    reduced=SimpleNamespace(field=field,components=2,base={'p0':{linear:{(linear,zero):np.array([.2,.3])}},'p1':{},'p2':{}})
    data=_pack(reduced);shift=np.frombuffer(cubic,dtype=np.int8)
    group=_find(0,shift,data);assert group>=0
    assert data.shifts.dtype==np.int8 and data.modes.dtype==np.int16
    assert data.modes[data.terms[group],0]==136
    np.testing.assert_allclose(_bare(group,np.zeros(n,np.int64),data),np.full(2,1.25*np.sqrt(6)))
