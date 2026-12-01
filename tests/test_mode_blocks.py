"""Fixed mode partitions, kinetic separation and coherent cross-block properties."""
from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest

from matrix_trinity.mode_blocks import VibrationalModePartition, solve_mode_blocks
from matrix_trinity import SonicPropertyDerivatives
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field, solve_sonic_gvpt2
from matrix_trinity.native_resonant_property import NativeResonantProperty
from tests.test_trinity_reduced_transition_polynomials import _case


@pytest.mark.parametrize('options', [dict(coupled_blocks=((0, 1),), diagonal_modes=(1,)),
    dict(coupled_blocks=((0,),)), dict(diagonal_modes=(0, 1, 3)),
    dict(harmonic_modes=(False, 1, 2)), dict(coupled_blocks=((),), harmonic_modes=(0, 1, 2))])
def test_invalid_partitions(options):
    with pytest.raises(ValueError):
        VibrationalModePartition(3, **options)


def test_partition_masks_all_kinetic_axes_and_fixed_merging():
    p = VibrationalModePartition(4, ((0, 1),), (2,), (3,))
    tensors = tuple(np.ones((4,)*r) for r in (3, 4, 3, 4))
    projected, report = p.project_mechanics(*tensors)
    for value, rank in zip(projected, (3, 4, 3, 4)):
        assert np.count_nonzero(value) == 2**rank + 1
        assert not np.any(value[3])
        assert np.all(value[np.ix_(*((0, 1),)*rank)] == 1)
    assert report['metric_first']['omitted_nonzero'] > 0
    merged = p.merge(((1, 2), (2, 3)))
    assert merged.coupled_blocks == ((0, 1, 2, 3),)
    assert p.coupled_blocks == ((0, 1),)
    assert p == VibrationalModePartition(**p.as_dict())
    assert all(np.all(t == 1) for t in tensors)


def test_nonabelian_actions_and_whole_block_permutations():
    theta = 2*np.pi/3
    c3 = np.eye(3); c3[:2, :2] = [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    reflection = np.diag([1., -1., 1.])
    p = VibrationalModePartition(3, ((0, 1),), harmonic_modes=(2,))
    p.validate_symmetry((c3, reflection))
    with pytest.raises(ValueError, match='symmetry mixes'):
        VibrationalModePartition(3, diagonal_modes=(0, 1), harmonic_modes=(2,)).validate_symmetry((c3,))
    swap = np.eye(4)[[2, 3, 0, 1]]
    VibrationalModePartition(4, ((0, 1), (2, 3))).validate_symmetry((swap,))
    VibrationalModePartition(3, harmonic_modes=(0, 1, 2)).validate_symmetry((c3, reflection))


@pytest.mark.parametrize('metric', [False, True])
@pytest.mark.parametrize('three_tiers', [False, True])
def test_factorized_energies_and_property_orders_against_full_solver(metric, three_tiers):
    rng, _, field, _ = _case(3, metric)
    p = (VibrationalModePartition(3, ((0,),), (1,), (2,)) if three_tiers else
         VibrationalModePartition(3, ((0, 1),), (2,)))
    field = replace(field, pseudopotential_cm=17.)
    model = solve_mode_blocks(field, p, coordinate_id='common', max_quanta=3,
                             solver_options={'resonance_policy': 'none'})
    modal = _modalize_sonic_field(field)
    projected, _ = p.project_mechanics(*modal[2:])
    reference_modal = (*modal[:2], *projected)
    reference = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy='none',
                                 _workspace={'modalized': reference_modal})
    np.testing.assert_allclose(model.zero_point_cm, reference.zero_point_cm, atol=2e-10)
    lookup = {s: i for i, s in enumerate(reference.states)}
    configs, occupations = [], []
    for state in reference.states:
        if sum(state) <= 2:
            configs.append([r.states.index(tuple(state[i] for i in b))
                            for b, r in zip(p.blocks, model.results)])
            occupations.append(state)
    np.testing.assert_allclose(model.energies(configs), reference.energies_cm[[lookup[s] for s in occupations]], atol=2e-10)
    arrays = tuple(rng.normal(size=(2,)+(3,)*rank) for rank in (1, 2, 3))
    derivatives = SonicPropertyDerivatives(*arrays)
    prop = model.properties(derivatives, coordinate_id='common')
    native = NativeResonantProperty.from_gvpt2(reference, field, derivatives, modalized=reference_modal)
    # Cold, hot, overtone and simultaneous changes in independent blocks.
    initial_ids = np.array([0, 1, 2, 3, 1, 2, 0, 4])
    final_ids = np.array([1, 2, 3, 4, 5, 0, 6, 7])
    expected = []
    for a, b in zip(initial_ids, final_ids):
        n, f = occupations[a], occupations[b]
        reverse = (sum(f), lookup[f]) < (sum(n), lookup[n])
        value = native.moments(np.array([f if reverse else n]), np.array([n if reverse else f]))[0]
        expected.append(value.conj() if reverse else value)
    actual = prop.moments(np.asarray(configs)[initial_ids], np.asarray(configs)[final_ids])
    np.testing.assert_allclose(actual, expected, atol=3e-11, rtol=3e-11)
    reverse = prop.moments(np.asarray(configs)[final_ids], np.asarray(configs)[initial_ids])
    np.testing.assert_allclose(reverse, actual.conj(), atol=3e-11, rtol=3e-11)
    assert model.diagnostics['full_product_basis_constructed'] is False
    assert model.diagnostics['mechanical_projection']['metric_first']['omitted_norm'] > 0 if metric else True


def test_electric_mixed_terms_survive_mechanical_separation():
    _, _, field, _ = _case(3, False)
    p = VibrationalModePartition(3, harmonic_modes=(0, 1, 2))
    model = solve_mode_blocks(field, p, coordinate_id='q', max_quanta=3)
    d1 = np.zeros((1, 3)); d2 = np.zeros((1, 3, 3)); d3 = np.zeros((1, 3, 3, 3))
    d2[0, 0, 1] = d2[0, 1, 0] = 2.
    for ids in set(permutations((0, 0, 2))):
        d3[(0, *ids)] = 6.
    derivatives = SonicPropertyDerivatives(d1, d2, d3)
    prop = model.properties(derivatives, coordinate_id='q')
    # D01*q0*q1 and D002/2*q0**2*q2.
    moments = prop.moments([[0, 0, 0], [1, 0, 0]], [[1, 1, 0], [1, 0, 1]])
    np.testing.assert_allclose(moments[0, 1, 0], 1.)
    np.testing.assert_allclose(moments[1, 2, 0], 4.5/np.sqrt(2))
    harmonic_electric = model.properties(derivatives, coordinate_id='q', property_partition=p)
    assert not np.any(harmonic_electric.moments([[0, 0, 0]], [[1, 1, 0]]))
    with pytest.raises(ValueError, match='coordinate_id'):
        model.properties(derivatives, coordinate_id='wrong')


def test_large_product_space_is_not_enumerated_and_hot_rates_are_analytic():
    from matrix_trinity.mode_blocks import _modal_field
    from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2
    n = 20; omega = 700.+np.arange(n)*51
    field = _modal_field(omega, tuple(np.zeros((n,)*r) for r in (3, 4, 3, 4)), 'complete')
    p = VibrationalModePartition(n, harmonic_modes=tuple(range(n)))
    model = solve_mode_blocks(field, p, coordinate_id='twenty')
    assert model.diagnostics['product_state_count'] == 4**n
    assert sum(model.diagnostics['block_state_counts']) == 4*n
    prop = model.properties(SonicPropertyDerivatives(np.ones((1, n))), coordinate_id='twenty')
    initial = np.zeros((2, n), int); final = initial.copy()
    initial[:, 7] = [1, 2]; final[:, 7] = [0, 1]
    rates = prop.emission_rates(initial, final)
    np.testing.assert_allclose(rates, EINSTEIN_PER_CM3_AU2*omega[7]**3*np.array([.5, 1.]), rtol=2e-12)
    with pytest.raises(ValueError, match='eigenlevel'):
        model.energies(np.full((1, n), 4))
    with pytest.raises(MemoryError, match='budget'):
        model.properties(SonicPropertyDerivatives(np.ones((1, n))), coordinate_id='twenty', maximum_workspace_bytes=1)


def test_exact_local_fermi_polyad_and_cross_block_transition():
    from matrix_trinity.mode_blocks import _modal_field
    w = np.array([700., 1000., 2000.]); f3 = np.zeros((3,)*3)
    for ids in set(permutations((1, 1, 2))):
        f3[ids] = 40.
    tensors = (f3, np.zeros((3,)*4), np.zeros((3,)*3), np.zeros((3,)*4))
    field = _modal_field(w, tensors, 'complete')
    model = solve_mode_blocks(field, VibrationalModePartition(3, ((1, 2),), harmonic_modes=(0,)),
        coordinate_id='fermi', max_quanta=2, solver_options={'resonance_policy': 'intensity'})
    assert model.results[1].blocks
    d2 = np.zeros((1, 3, 3)); d2[0, 0, 2] = d2[0, 2, 0] = 1.
    prop = model.properties(SonicPropertyDerivatives(np.zeros((1, 3)), d2), coordinate_id='fermi')
    root = model.results[1].states.index((0, 1))
    moments = prop.moments([[0, 0]], [[1, root]])
    local = prop._local_moments(1, 0, root)
    factor = prop.factor_ids[1][(1,)]
    np.testing.assert_allclose(moments[0, 1:, 0], local[:2, factor]/np.sqrt(2), atol=1e-13)
    # Change root phases coherently; strengths and emission rates are invariant.
    result = model.results[1]
    blocks = tuple(dict(b, eigenvectors=np.asarray(b['eigenvectors'])*np.exp(
        1j*np.arange(len(b['indices']))*.41)[None]) for b in result.blocks)
    rotated = replace(model, results=(model.results[0], replace(result, blocks=blocks)))
    changed = rotated.properties(SonicPropertyDerivatives(np.zeros((1, 3)), d2), coordinate_id='fermi')
    np.testing.assert_allclose(abs(changed.moments([[0, 0]], [[1, root]])), abs(moments), atol=1e-13)


def test_energy_catalog_matches_finite_cartesian_product_and_checks_caps():
    from itertools import product
    _, _, field, _ = _case(3, False)
    p = VibrationalModePartition(3, harmonic_modes=(0, 1, 2))
    model = solve_mode_blocks(field, p, coordinate_id='catalog', max_quanta=2)
    states, energies = model.states_below(3000.)
    full = np.array(list(product(range(3), repeat=3)))
    all_energies = model.energies(full)
    expected = sorted((tuple(s), e) for s, e in zip(full, all_energies) if e <= 3000.)
    assert sorted((tuple(s), e) for s, e in zip(states, energies)) == expected
    assert np.all(np.diff(energies) >= 0)
    with pytest.raises(MemoryError, match='output'):
        model.states_below(3000., maximum_states=1)
    with pytest.raises(MemoryError, match='frontier'):
        model.states_below(3000., maximum_frontier=1)
    with pytest.raises(ValueError):
        model.states_below(np.inf)


def test_model_identity_changes_with_partition_and_property_not_timings():
    _, _, field, _ = _case(3, False)
    full = solve_mode_blocks(field, VibrationalModePartition(3, ((0, 1, 2),)),
                            coordinate_id='identity', max_quanta=2)
    split = solve_mode_blocks(field, VibrationalModePartition(3, ((0, 1),), (2,)),
                             coordinate_id='identity', max_quanta=2)
    repeat = solve_mode_blocks(field, VibrationalModePartition(3, ((0, 1),), (2,)),
                              coordinate_id='identity', max_quanta=2)
    assert full.model_id != split.model_id
    assert split.model_id == repeat.model_id
    prop = split.properties(SonicPropertyDerivatives(np.ones((1, 3))), coordinate_id='identity')
    other = split.properties(SonicPropertyDerivatives(np.ones((1, 3))*2), coordinate_id='identity')
    assert prop.property_id != other.property_id
    with pytest.raises(ValueError):
        split.results[0].energies_cm[0] = 1.


def test_existing_common_coordinate_blocks_define_the_same_partition():
    from matrix_trinity.vibronic_common_basis import CommonCoordinateBlock
    from matrix_trinity.vibronic_independent_modes import harmonic_mode_states
    h = harmonic_mode_states(100., maximum_quanta=2)
    blocks = [CommonCoordinateBlock((0,), h, h, 'common', 'diagonal'),
              CommonCoordinateBlock((1,), h, h, 'common', 'harmonic')]
    assert VibrationalModePartition.from_common_blocks(blocks) == VibrationalModePartition(2, diagonal_modes=(0,), harmonic_modes=(1,))


def test_closed_nonabelian_field_reaches_solver_and_property_selection():
    from matrix_trinity import solve_mode_blocks as public_solve
    from matrix_trinity.mode_blocks import _modal_field
    angle = 2*np.pi/3
    c3 = np.eye(3); c3[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    reflection = np.diag([1., -1., 1.])
    actions = tuple(np.linalg.matrix_power(c3, k) for k in range(3))
    actions += tuple(reflection @ a for a in actions)
    field = _modal_field(np.array([1000., 1000., 1400.]),
        tuple(np.zeros((3,)*r) for r in (3, 4, 3, 4)), 'complete')
    field = replace(field, symmetry_actions=actions)
    p = VibrationalModePartition(3, ((0, 1),), harmonic_modes=(2,))
    model = public_solve(field, p, coordinate_id='C3v', max_quanta=2)
    assert len(model.symmetry_actions) == 6
    broken = VibrationalModePartition(3, diagonal_modes=(0, 1), harmonic_modes=(2,))
    with pytest.raises(ValueError, match='symmetry mixes'):
        public_solve(field, broken, coordinate_id='C3v')
    with pytest.raises(ValueError, match='symmetry mixes'):
        model.properties(SonicPropertyDerivatives(np.ones((3, 3))), coordinate_id='C3v', property_partition=broken)


def test_harmonic_domain_is_explicit_and_not_limited_to_four_quanta():
    _, _, field, _ = _case(2, False)
    p = VibrationalModePartition(2, harmonic_modes=(0, 1))
    model = solve_mode_blocks(field, p, coordinate_id='high', max_quanta=7)
    assert tuple(map(lambda r: len(r.states), model.results)) == (8, 8)
    with pytest.raises(TypeError):
        solve_mode_blocks(field, p, coordinate_id='invalid', solver_options={'unknown_option': 1})


def test_archived_local_candidate_bases_preserve_requested_support():
    _, _, field, _ = _case(3, False)
    partition = VibrationalModePartition(3, ((0, 1),), diagonal_modes=(2,))
    candidates = (((0, 0), (1, 0), (0, 1), (1, 1)), ((0,), (1,)))
    model = solve_mode_blocks(field, partition, coordinate_id='archived', max_quanta=3,
        candidate_states_per_block=candidates, solver_options={'resonance_policy': 'none'})
    assert tuple(r.states for r in model.results) == candidates
    for local, local_field, modal in zip(model.results, model.fields, model.modalized):
        reference = solve_sonic_gvpt2(local_field, candidate_states=local.states,
            max_quanta=3, resonance_policy='none', _workspace={'modalized': modal})
        np.testing.assert_allclose(local.energies_cm, reference.energies_cm, atol=1e-12)
    with pytest.raises(ValueError, match='one candidate basis'):
        solve_mode_blocks(field, partition, coordinate_id='bad', candidate_states_per_block=(candidates[0],))
    with pytest.raises(ValueError, match='invalid or incomplete'):
        solve_mode_blocks(field, partition, coordinate_id='bad',
            candidate_states_per_block=(((0, 0), (1, 0)), candidates[1]))
