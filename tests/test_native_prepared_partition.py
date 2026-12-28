"""Rebind only exclusions; primitive tensors and numerical workspaces stay exact."""
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
import pytest
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty, _preparation_digest
from tests.test_trinity_reduced_transition_polynomials import _case


def setup(metric, momentum=False):
    rng, _, field, raw = _case(2, metric)
    common = dict(states=raw.states, frequencies_cm=raw.frequencies_cm, blocks=())
    old = SimpleNamespace(**common, direct_resonance_states=(((0, 1), (2, 0)),),
        virtual_fermi_shifts=(), virtual_fermi_zero_cm=.01)
    new = SimpleNamespace(**common,
        direct_resonance_states=(((0, 1), (2, 0)), ((2, 0), (0, 2))),
        virtual_fermi_shifts=((2, -1),), virtual_fermi_zero_cm=.005)
    prop = SonicPropertyDerivatives(*(rng.normal(size=(2,)+(2,)*rank)+
        1j*rng.normal(size=(2,)+(2,)*rank) for rank in (1, 2, 3)))
    controls = dict(momentum=momentum, moment_cache_bytes=1024**2,
        field_cache_bytes=1024**2, structural_cache_bytes=1024**2)
    return field, prop, old, new, controls


@pytest.mark.parametrize('metric', [False, True])
@pytest.mark.parametrize('momentum', [False, True])
def test_rebound_masks_fermi_flags_cold_and_hot_orders_match_full_rebuild(metric, momentum, monkeypatch):
    field, prop, old, new, controls = setup(metric, momentum)
    before = NativeResonantProperty.from_gvpt2(old, field, prop, **controls)
    initial = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [2, 0]])
    final = np.array([[0, 1], [0, 2], [2, 0], [1, 0], [0, 2]])
    before.moments(initial, final); before.share_structural_cache()
    fresh = NativeResonantProperty.from_gvpt2(new, field, prop, **controls)
    expected = fresh.moments(initial, final)
    def forbidden(*args, **kwargs):
        raise AssertionError('primitive Hamiltonian was rebuilt')
    monkeypatch.setattr('matrix_trinity.native_resonant_property.PairReducedField', forbidden)
    rebound = NativeResonantProperty.from_gvpt2(new, field, prop, prepared=before, **controls)
    for key in fresh.data._fields:
        np.testing.assert_array_equal(getattr(rebound.data, key), getattr(fresh.data, key))
    np.testing.assert_array_equal(rebound.moments(initial, final), expected)
    assert rebound.data.modes is before.data.modes
    assert rebound.data.hamiltonian_coefficients is before.data.hamiltonian_coefficients
    assert rebound.data.coefficients is before.data.coefficients
    assert rebound.data.mask_states is not before.data.mask_states
    assert rebound._local is not before._local and rebound._moment_cache is not before._moment_cache
    assert rebound._moment_cache_lock is not before._moment_cache_lock
    assert rebound._cold_correction is not before._cold_correction or momentum or metric
    assert rebound.data.fermi_zero != before.data.fermi_zero


def test_changed_inputs_controls_or_prepared_arrays_cannot_be_reused():
    field, prop, old, new, controls = setup(True)
    before = NativeResonantProperty.from_gvpt2(old, field, prop, **controls)
    altered = SonicPropertyDerivatives(prop.first*1.01, prop.second, prop.third)
    with pytest.raises(ValueError, match='inputs or controls'):
        NativeResonantProperty.from_gvpt2(new, field, altered, prepared=before, **controls)
    for name in ('quartic_sonic', 'metric_first_sonic', 'metric_second_sonic'):
        changed = replace(field, **{name:getattr(field, name)*1.01})
        with pytest.raises(ValueError, match='inputs or controls'):
            NativeResonantProperty.from_gvpt2(new, changed, prop, prepared=before, **controls)
    with pytest.raises(ValueError, match='inputs or controls'):
        NativeResonantProperty.from_gvpt2(new, field, prop, prepared=before, **dict(controls, maximum_work=1000))
    before.data.hamiltonian_coefficients[0] += 1
    with pytest.raises(ValueError, match='tables changed'):
        NativeResonantProperty.from_gvpt2(new, field, prop, prepared=before, **controls)


def test_support_guard_can_change_without_rebuilding_and_remains_validated():
    field, prop, old, new, controls = setup(True)
    before = NativeResonantProperty.from_gvpt2(old, field, prop, **controls)
    rebound = NativeResonantProperty.from_gvpt2(new, field, prop, prepared=before, support_wave_limit=.3, **controls)
    assert rebound.data.support_wave_limit == .3 and np.isinf(before.data.support_wave_limit)
    for bad in (0., -1., np.nan):
        with pytest.raises(ValueError, match='Positive support'):
            NativeResonantProperty.from_gvpt2(new, field, prop, prepared=before, support_wave_limit=bad, **controls)


def test_digest_includes_empty_array_shape_and_scalar_values():
    assert _preparation_digest([np.empty((0, 2)), 3.]) != _preparation_digest([np.empty((0, 3)), 3.])
    assert _preparation_digest([np.empty((0, 2)), 3.]) != _preparation_digest([np.empty((0, 2)), 4.])


def test_rebound_resources_follow_requested_factory_controls_not_later_source_tuning():
    field, prop, old, new, controls = setup(True)
    before = NativeResonantProperty.from_gvpt2(old, field, prop, **controls)
    before.maximum_work = 1; before.structural_cache_bytes = 0
    rebound = NativeResonantProperty.from_gvpt2(new, field, prop, prepared=before, **controls)
    assert rebound.maximum_work == 100000000
    assert rebound.structural_cache_bytes == controls['structural_cache_bytes']
    assert before.maximum_work == 1 and before.structural_cache_bytes == 0
