"""Native effective properties against independent reduced coefficients."""
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_trinity import SonicPropertyDerivatives
from matrix_trinity.gvpt2_spectroscopy import _curvilinear_basis_moments_by_order, _direct_polyad_exclusions
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.reduced_resonant_transitions import PairReducedField, PairReducedProperty
from tests.test_trinity_reduced_transition_polynomials import _case


def test_vectorized_direct_masks_keep_only_direct_edges_and_explicit_states():
    states = tuple((i, 0) for i in range(6))
    h = np.array([[0, 1e-12, 2e-12, 0], [1e-12, 0, 1., 0],
                  [2e-12, 1., 0, 1j], [0, 0, -1j, 0]])
    result = SimpleNamespace(states=states, blocks=(dict(indices=np.array([0, 2, 3, 5]),
        hamiltonian_cm=h, direct_resonance_states=((states[1], states[4]),)),))
    actual = _direct_polyad_exclusions(result)
    assert actual[states[0]] == frozenset((states[0], states[3]))
    assert states[5] not in actual[states[0]]  # No transitive closure.
    assert actual[states[1]] == frozenset((states[1], states[4]))
    assert actual[states[5]] == frozenset((states[5], states[3]))


def test_native_preparation_matches_python_tables_without_unused_shift_codes():
    from matrix_trinity.native_resonant_property import _pack, _packed_parities
    from matrix_trinity.reduced_resonant_transitions import _gf2_basis, _gf2_reduce, _parity_mask
    rng, tensors, _, _ = _case(3, True)
    arrays = tuple(rng.normal(size=(2,)+(3,)*r) for r in (1, 2, 3))
    field = PairReducedField(*tensors, {}, prepare_codes=False)
    assert not field.shift_codes and not field.support_codes
    native = NativeResonantProperty(field, *arrays)
    reference = PairReducedProperty(PairReducedField(*tensors, {}), *arrays)
    for actual, expected in zip(native.data, _pack(reference)):
        np.testing.assert_array_equal(actual, expected)
    assert all(_gf2_reduce(v, native.h_symmetry_basis) == 0 for v in reference.h_symmetry_basis)
    assert all(_gf2_reduce(v, reference.h_symmetry_basis) == 0 for v in native.h_symmetry_basis)
    assert native.allowed_property_cosets == reference.allowed_property_cosets
    # Above 64 bits, the mask must retain every mode and the sign parity.
    shifts = rng.integers(-3, 4, (101, 137))
    expected = {_parity_mask(s) for s in shifts}
    assert set(_packed_parities(shifts, chunk_size=17)) == expected
    basis = _gf2_basis(expected)
    assert {_gf2_reduce(v, basis) for v in expected} == {0}


@pytest.mark.parametrize('metric', [False, True])
@pytest.mark.parametrize('momentum', [False, True])
def test_native_orders_cold_hot_and_direct_exclusions(metric, momentum):
    rng, tensors, field, raw = _case(2, metric)
    direct = (((1, 0), (0, 2)), ((0, 2), (2, 0)))
    labels = sorted({n for pair in direct for n in pair})
    result = SimpleNamespace(frequencies_cm=raw.frequencies_cm, states=raw.states,
        blocks=(dict(indices=[raw.states.index(n) for n in labels],
                     hamiltonian_cm=np.zeros((len(labels),)*2), direct_resonance_states=direct),))
    arrays = tuple(rng.normal(size=(3,)+(2,)*rank) for rank in (1, 2, 3))
    native = NativeResonantProperty(PairReducedField(*tensors, _direct_polyad_exclusions(result)),
                                    *arrays, momentum=momentum)
    reduced = PairReducedProperty(PairReducedField(*tensors, _direct_polyad_exclusions(result)), *arrays, momentum=momentum)
    for initial in ((0, 0), (1, 0), (0, 1), (2, 0)):
        initials = np.repeat([initial], len(raw.states), axis=0)
        actual = native.moments(initials, np.asarray(raw.states))
        expected = np.array([reduced.moment(initial, final) for final in raw.states])
        np.testing.assert_allclose(actual, expected, atol=3e-12, rtol=3e-12)


def test_native_exact_fermi_and_pole_first_fundamental():
    from matrix_trinity import solve_sonic_gvpt2
    from tests.test_trinity_resonance_screening import _field
    omega = np.array([1000., 2000.])
    f3 = np.zeros((2,)*3)
    f3[0, 0, 1] = f3[0, 1, 0] = f3[1, 0, 0] = 40.
    field = _field(omega, f3, np.zeros((2,)*4))
    result = solve_sonic_gvpt2(field, resonance_policy='intensity', max_quanta=2,
                             candidate_states=((0, 0), (1, 0), (0, 1), (2, 0)))
    prop = SonicPropertyDerivatives(np.ones((3, 2)), np.ones((3, 2, 2))*.1, np.ones((3, 2, 2, 2))*.01)
    native = NativeResonantProperty.from_gvpt2(result, field, prop)
    for initial in ((0, 0), (0, 1)):
        actual = native.moments(np.repeat([initial], len(result.states), axis=0), np.array(result.states))
        reference = _curvilinear_basis_moments_by_order(result, prop, 3, field, initial_state=initial)
        np.testing.assert_allclose(actual.transpose(1, 0, 2), reference, atol=2e-12)
    unmasked = NativeResonantProperty(PairReducedField(omega, f3, np.zeros((2,)*4),
        np.zeros((2,)*3), np.zeros((2,)*4), {}), prop.first, prop.second, prop.third)
    with pytest.raises(ValueError, match='unresolved'):
        unmasked.moments(np.array([[0, 1]]), np.array([[1, 0]]))


def test_native_operator_and_adjoint_reuse_without_pair_table(monkeypatch):
    rng, tensors, _, raw = _case(2, True)
    arrays = tuple(rng.normal(size=(2,)+(2,)*r) for r in (1, 2, 3))
    native = NativeResonantProperty(PairReducedField(*tensors, {}), *arrays)
    reduced = PairReducedProperty(PairReducedField(*tensors, {}), *arrays)
    basis = np.asarray(raw.states[:8])
    operators = native.operators(basis, coordinate_id='native', cached_columns=1)
    matrix = np.zeros((2, len(basis), len(basis)), complex)
    for j, n in enumerate(basis):
        for i, f in enumerate(basis):
            reverse = (sum(f), i) < (sum(n), j)
            value = sum(reduced.moment(tuple(f if reverse else n), tuple(n if reverse else f)))
            matrix[:, i, j] = value.conj() if reverse else value
    x = rng.normal(size=(len(basis), 2))+1j*rng.normal(size=(len(basis), 2))
    calls = []
    original = native.moments
    def counted(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(native, 'moments', counted)
    operators[0]@x
    acquired = len(calls)
    operators[1]@x
    assert len(calls) == acquired  # components share a packet beyond cache capacity
    with pytest.raises(MemoryError, match='workspace'):
        native.operators(basis, coordinate_id='native', maximum_workspace_bytes=1)
    limited = native.operators(basis, coordinate_id='native', maximum_input_sources=1)
    with pytest.raises(MemoryError, match='source'):
        limited[0]@x
    for k, op in enumerate(operators):
        np.testing.assert_allclose(op@x, matrix[k]@x, atol=2e-12)
        np.testing.assert_allclose(op.H@x[:, 0], matrix[k].conj().T@x[:, 0], atol=2e-12)
    with pytest.raises(MemoryError, match='work budget'):
        NativeResonantProperty(PairReducedField(*tensors, {}), *arrays, maximum_work=1).moments(basis[:1], basis[1:2])


def test_native_gvpt2_bridge_matches_coherent_resolved_rates():
    from matrix_trinity.quantum_dynamics import gvpt2_quantum_dynamics, EINSTEIN_PER_CM3_AU2
    from matrix_trinity.spectroscopic_inference import SelectedTransitionWorkspace
    rng, _, field, raw = _case(2, True)
    states = raw.states[:8]
    indices = [1, 2, 5]
    vectors, _ = np.linalg.qr(rng.normal(size=(3, 3))+1j*rng.normal(size=(3, 3)))
    result = SimpleNamespace(states=states, frequencies_cm=raw.frequencies_cm,
        energies_cm=np.arange(len(states))*350.,
        blocks=(dict(indices=indices, basis_to_root=[2, 0, 1], eigenvectors=vectors,
                     hamiltonian_cm=np.ones((3, 3))),))
    prop = SonicPropertyDerivatives(*(rng.normal(size=(3,)+(2,)*rank) for rank in (1, 2, 3)))
    bridge = gvpt2_quantum_dynamics(result, coordinate_id='native-test', field=field, derivatives=prop)
    source = 5
    targets, rates, _ = bridge['radiative'].outgoing(source)
    lower = np.flatnonzero(result.energies_cm < result.energies_cm[source])
    with SelectedTransitionWorkspace(result, field, prop) as workspace:
        moments = workspace.moments(np.column_stack((np.full(len(lower), source), lower))).sum(axis=1)
    expected = EINSTEIN_PER_CM3_AU2*(result.energies_cm[source]-result.energies_cm[lower])**3*np.sum(abs(moments)**2, axis=1)
    actual = np.zeros(len(states)); actual[targets] = rates
    np.testing.assert_allclose(actual[lower], expected, rtol=3e-12, atol=1e-12)
    assert bridge['diagnostics']['native_resonant_property']
    with pytest.raises(ValueError, match='choose'):
        gvpt2_quantum_dynamics(result, [np.eye(len(states))]*3, coordinate_id='native-test', field=field)


def test_parallel_columns_resume_completed_tiles(tmp_path, monkeypatch):
    from itertools import product
    rng, tensors, _, _ = _case(2, True)
    arrays = tuple(rng.normal(size=(2,)+(2,)*rank) for rank in (1, 2, 3))
    native = NativeResonantProperty(PairReducedField(*tensors, {}), *arrays)
    basis = np.array([n for n in product(range(6), repeat=2) if sum(n) <= 5])
    x = np.zeros(len(basis)); x[0] = 1
    def stop(progress):
        if progress['completed'] == 16 and not progress['restored']:
            raise RuntimeError('simulated interruption')
    interrupted = native.operators(basis, coordinate_id='resume', cache_directory=tmp_path, progress=stop)
    with pytest.raises(RuntimeError, match='interruption'):
        interrupted[0]@x
    calls = []
    original = native.moments
    def counted(initial, final):
        calls.append(len(initial))
        return original(initial, final)
    monkeypatch.setattr(native, 'moments', counted)
    restored = native.operators(basis, coordinate_id='resume', cache_directory=tmp_path, workers=3)
    value = restored[0]@x
    assert calls == [len(basis)-16]
    fresh = native.operators(basis, coordinate_id='resume')
    np.testing.assert_array_equal(value, fresh[0]@x)
    y = rng.normal(size=(len(basis), 2))
    np.testing.assert_array_equal(restored[1]@y, fresh[1]@y)
    assert not list(tmp_path.rglob('partial_*.npz'))


def test_seed_complex_moments_reuses_all_orders_without_reacquisition(monkeypatch):
    rng, tensors, _, raw = _case(2, True)
    arrays = tuple(rng.normal(size=(2,)+(2,)*rank) for rank in (1, 2, 3))
    native = NativeResonantProperty(PairReducedField(*tensors, {}), *arrays)
    reduced = PairReducedProperty(PairReducedField(*tensors, {}), *arrays)
    basis = np.asarray(raw.states[:8])
    archive = {}
    for i in range(len(basis)):
        for j in range(i, len(basis)):
            source, target = sorted((i, j), key=lambda k: (sum(basis[k]), k))
            value = np.asarray(reduced.moment(tuple(basis[source]), tuple(basis[target])))
            archive[i, j] = value if source == i else value.conjugate()
    matrix = np.zeros((len(basis), len(basis)), complex)
    for i in range(len(basis)):
        for j in range(len(basis)):
            value = archive[min(i, j), max(i, j)].sum(axis=0)[0]
            matrix[j, i] = value if i <= j else value.conjugate()
    def forbidden(*args):
        raise AssertionError('known moments were reacquired')
    monkeypatch.setattr(native, 'moments', forbidden)
    ops = native.operators(basis, coordinate_id='saved', known_moments=archive, reference_id='qualified-reference', workers=3)
    x = rng.normal(size=(len(basis), 2))+1j*rng.normal(size=(len(basis), 2))
    np.testing.assert_allclose(ops[0]@x, matrix@x, atol=1e-14)
    with pytest.raises(ValueError, match='provenance'):
        native.operators(basis, coordinate_id='saved', known_moments=archive)


def test_shared_emission_packets_match_separate_complex_sources(monkeypatch):
    from matrix_trinity.quantum_dynamics import gvpt2_emission_packets, gvpt2_quantum_dynamics, EINSTEIN_PER_CM3_AU2
    rng, _, field, raw = _case(2, True)
    states = raw.states[:8]
    vectors, _ = np.linalg.qr(rng.normal(size=(3, 3))+1j*rng.normal(size=(3, 3)))
    result = SimpleNamespace(states=states, frequencies_cm=raw.frequencies_cm,
        energies_cm=np.arange(len(states))*350.,
        blocks=(dict(indices=[1, 2, 5], basis_to_root=[2, 0, 1], eigenvectors=vectors,
                     hamiltonian_cm=np.ones((3, 3))),))
    prop = SonicPropertyDerivatives(*(rng.normal(size=(6,)+(2,)*rank) for rank in (1, 2, 3)))
    native = NativeResonantProperty.from_gvpt2(result, field, prop, moment_cache_bytes=0)
    sources = np.array([1, 5, 7])
    original = native.moments
    calls = []
    def counted(initial, final):
        calls.append(len(initial))
        return original(initial, final)
    monkeypatch.setattr(native, 'moments', counted)
    batch = gvpt2_emission_packets(result, native, sources, coordinate_id='shared',
                                   operator_controls=dict(workers=2))
    shared_pairs = sum(calls); calls.clear()
    for j, source in enumerate(sources):
        operators = native.operators(np.asarray(states), coordinate_id='shared')
        rotated = []
        for first in (0, 3):
            rotated.extend(gvpt2_quantum_dynamics(result, operators[first:first+3],
                           coordinate_id='shared')['dipoles_eigenbasis_au'])
        unit = np.eye(len(states))[:, source]
        packet = np.column_stack([op@unit for op in rotated])
        gap = result.energies_cm[source]-result.energies_cm
        packet[gap <= 0] = 0
        np.testing.assert_allclose(batch['packets_au'][:, :, j], packet, atol=3e-12)
        rates = EINSTEIN_PER_CM3_AU2*np.maximum(gap, 0)[:, None]**3*np.sum(abs(packet.reshape(len(states), 2, 3))**2, axis=2)
        np.testing.assert_allclose(batch['rates_s_inverse'][:, :, j], rates, atol=1e-12, rtol=3e-12)
    assert shared_pairs < sum(calls)
    with pytest.raises(MemoryError, match='workspace'):
        gvpt2_emission_packets(result, native, sources, coordinate_id='shared',
                               operator_controls=dict(maximum_workspace_bytes=1))
    with pytest.raises(ValueError, match='unique'):
        gvpt2_emission_packets(result, native, [1, 1], coordinate_id='shared')


def test_carried_hash_codes_wrap_exactly_above_64_modes():
    from matrix_trinity.native_resonant_property import _hash
    rng = np.random.default_rng(7021)
    weights = rng.integers(1, np.iinfo(np.uint64).max, 137, dtype=np.uint64)
    mask = (1 << 64)-1
    for _ in range(100):
        n = rng.integers(0, 2**30, 137, dtype=np.int64)
        step = rng.integers(-4, 5, 137, dtype=np.int64)
        first, delta = int(_hash(n, weights)), int(_hash(step, weights))
        assert int(_hash(n+step, weights)) == (first+delta)&mask
        assert int(_hash(-step, weights)) == (-delta)&mask


def test_carried_field_hashes_preserve_moments_with_total_collisions():
    rng, tensors, _, _ = _case(3, True)
    arrays = tuple(rng.normal(size=(2,)+(3,)*rank) for rank in (1, 2, 3))
    native = NativeResonantProperty(PairReducedField(*tensors, {}), *arrays, moment_cache_bytes=0)
    initial = np.array([[2, 0, 0], [1, 0, 1], [0, 1, 0], [1, 1, 0]])
    final = np.array([[0, 1, 2], [0, 2, 0], [1, 0, 2], [0, 0, 2]])
    expected = native.moments(initial, final)
    native.data = native.data._replace(weights=np.zeros_like(native.data.weights),
                                       hashes=np.zeros_like(native.data.hashes))
    np.testing.assert_array_equal(native.moments(initial, final), expected)
