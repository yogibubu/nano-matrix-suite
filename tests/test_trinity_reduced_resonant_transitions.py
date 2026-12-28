"""Pair-selective reduced equations versus the independent state contraction."""
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_trinity import SonicPropertyDerivatives, SonicMomentumPropertyDerivatives
from matrix_trinity.gvpt2_spectroscopy import _curvilinear_basis_moments_by_order, _direct_polyad_exclusions
from matrix_trinity.reduced_resonant_transitions import PairReducedField, PairReducedProperty
from tests.test_trinity_reduced_transition_polynomials import _case


@pytest.mark.parametrize('metric', (False, True))
@pytest.mark.parametrize('momentum', (False, True))
def test_reduced_resonant_cold_hot_and_normalization(metric, momentum):
    rng, tensors, field, raw = _case(2, metric)
    pairs = (((1, 0), (0, 2)), ((0, 2), (2, 0)), ((1, 0), (0, 3)))
    block_states = sorted({s for pair in pairs for s in pair})
    indices = tuple(raw.states.index(s) for s in block_states)
    result = SimpleNamespace(frequencies_cm=raw.frequencies_cm, states=raw.states,
        blocks=({'indices': indices, 'hamiltonian_cm': np.zeros((len(indices),)*2),
                 'direct_resonance_states': pairs},))
    arrays = tuple(rng.normal(size=(2,) + (2,) * rank) for rank in (1, 2, 3))
    cls = SonicMomentumPropertyDerivatives if momentum else SonicPropertyDerivatives
    reduced = PairReducedProperty(PairReducedField(*tensors, _direct_polyad_exclusions(result)),
                                  *arrays, momentum=momentum)
    for initial in ((0, 0), (1, 0), (0, 1), (2, 0)):
        reference = _curvilinear_basis_moments_by_order(result, cls(*arrays), 2, field,
            initial_state=initial, momentum=momentum, explicit_formulas=False)
        values = np.array([reduced.moment(initial, final) for final in result.states])
        np.testing.assert_allclose(values.transpose(1, 0, 2), reference, atol=3e-12, rtol=3e-12)


@pytest.mark.parametrize('momentum', (False, True))
def test_three_mode_operational_route_is_reduced_and_shares_field(monkeypatch, momentum):
    import matrix_trinity.gvpt2_spectroscopy as spectroscopy
    import matrix_trinity.reduced_resonant_transitions as reduction
    rng, _tensors, field, raw = _case(3, True)
    pairs = (((1, 0, 0), (0, 2, 0)), ((0, 2, 0), (2, 0, 0)),
             ((1, 0, 0), (0, 0, 3)))
    selected = sorted({s for pair in pairs for s in pair})
    result = SimpleNamespace(frequencies_cm=raw.frequencies_cm, states=raw.states,
        blocks=({'indices': tuple(raw.states.index(s) for s in selected),
                 'hamiltonian_cm': np.zeros((len(selected),) * 2),
                 'direct_resonance_states': pairs},))
    cls = SonicMomentumPropertyDerivatives if momentum else SonicPropertyDerivatives
    arrays = tuple(rng.normal(size=(3,) + (3,) * rank) for rank in (1, 2, 3))
    derivatives = cls(*arrays)
    reference = {initial: _curvilinear_basis_moments_by_order(result, derivatives, 3, field,
        initial_state=initial, momentum=momentum, explicit_formulas=False)
        for initial in ((0, 0, 0), (1, 0, 0), (0, 1, 0))}
    calls = []
    prepare = reduction._hamiltonian_coefficients
    def counted(*args):
        calls.append(1)
        return prepare(*args)
    def forbidden(*args, **kwargs):
        raise AssertionError('production invoked the oscillator-state contraction')
    monkeypatch.setattr(reduction, '_hamiltonian_coefficients', counted)
    for name in ('_canonical_cubic_terms', '_cubic_couplings', '_SelectedOperatorEvaluator',
                 '_property_couplings', '_selected_property_element'):
        monkeypatch.setattr(spectroscopy, name, forbidden)
    cache = {}
    for initial in reference:
        reduced = _curvilinear_basis_moments_by_order(result, derivatives, 3, field,
            initial_state=initial, momentum=momentum, transition_backend="reduced", _reduced_cache=cache)
        np.testing.assert_allclose(reduced, reference[initial], atol=4e-12, rtol=4e-12)
    # The same field reduction serves different property component counts.
    for count in (6, 9, 27):
        other = cls(*(rng.normal(size=(count,) + (3,) * rank) for rank in (1, 2, 3)))
        values = _curvilinear_basis_moments_by_order(result, other, count, field,
            initial_state=(1, 0, 0), momentum=momentum, transition_backend="reduced", _reduced_cache=cache)
        assert np.asarray(values).shape == (3, len(raw.states), count)
    assert len(calls) == 1


def test_exact_resonance_masks_only_selected_pairs_before_division(monkeypatch):
    from matrix_trinity import solve_sonic_gvpt2, sonic_gvpt2_spectrum
    from tests.test_trinity_resonance_screening import _field
    omega = np.array((1000., 2000.))
    f3 = np.zeros((2,) * 3)
    f3[0, 0, 1] = f3[0, 1, 0] = f3[1, 0, 0] = 40.
    zeros = np.zeros((2,) * 4)
    field = _field(omega, f3, zeros)
    result = solve_sonic_gvpt2(field, resonance_policy='intensity', max_quanta=2,
        candidate_states=((0, 0), (1, 0), (0, 1), (2, 0)))
    derivatives = SonicPropertyDerivatives(np.ones((3, 2)), np.ones((3, 2, 2)) * .1,
                                          np.ones((3, 2, 2, 2)) * .01)
    forward_transition = None
    for initial in ((0, 0), (0, 1)):
        reduced = _curvilinear_basis_moments_by_order(result, derivatives, 3, field, initial_state=initial)
        full = _curvilinear_basis_moments_by_order(result, derivatives, 3, field,
                                                  initial_state=initial, explicit_formulas=False)
        expected = np.asarray(full).copy()
        if initial == (0, 0):
            # For this field only F_001 and its permutations are nonzero.
            # The SI rectilinear correction, after removing the 1:2 pole,
            # leaves the sum-frequency term for the upper fundamental.
            fundamental = result.states.index((0, 1))
            linear = SonicPropertyDerivatives(derivatives.first,
                                             np.zeros_like(derivatives.second),
                                             np.zeros_like(derivatives.third))
            generic_linear = _curvilinear_basis_moments_by_order(
                result, linear, 3, field, initial_state=initial, explicit_formulas=False
            )[2][fundamental]
            sum_frequency = omega[1] + 2 * omega[0]
            pole_first_linear = derivatives.first[:, 1] * f3[0, 0, 1]**2 / (32 * np.sqrt(2)) * (
                1 / (omega[1] * sum_frequency) + 1 / sum_frequency**2
            )
            replacement = pole_first_linear - generic_linear
            assert np.max(abs(replacement)) > 1e-6
            expected[2, fundamental] += replacement
            forward_transition = np.asarray(reduced)[:, fundamental].copy()
        else:
            vacuum = result.states.index((0, 0))
            # The same Hermitian coordinate operator supplies the reverse
            # transition, including its collected analytic remainder.
            expected[2, vacuum] += replacement.conjugate()
            np.testing.assert_allclose(
                np.asarray(reduced)[:, vacuum], forward_transition.conjugate(),
                atol=3e-12, rtol=0.0,
            )
        np.testing.assert_allclose(reduced, expected, atol=3e-12)
        spectrum = sonic_gvpt2_spectrum(result, dipole=derivatives, field=field, initial_state=initial)
        assert np.all(np.isfinite(spectrum.ir_intensities_km_mol))
    complete = sonic_gvpt2_spectrum(result, dipole=derivatives, field=field)
    selected = sonic_gvpt2_spectrum(
        result, dipole=derivatives, field=field, transition_states=((0, 1),),
    )
    selected_indices = [result.states.index(state) for state in selected.evaluated_states]
    np.testing.assert_allclose(
        selected.dipole_moments_au[selected_indices],
        complete.dipole_moments_au[selected_indices], atol=3e-12,
    )
    assert {(0, 1), (2, 0)}.issubset(selected.evaluated_states)
    # Neither the default second-order path nor the legacy first-order
    # diagnostic may invoke the reference oscillator-action machinery.
    import matrix_trinity.gvpt2_spectroscopy as spectroscopy
    def forbidden(*args, **kwargs):
        raise AssertionError('production invoked oscillator-state contraction')
    for name in ('_apply', '_cubic_couplings', '_SelectedOperatorEvaluator',
                 '_property_couplings', '_selected_property_element'):
        monkeypatch.setattr(spectroscopy, name, forbidden)
    for order, supplied_field in (('second', field), ('first', field), ('first', None)):
        spectrum = sonic_gvpt2_spectrum(result, dipole=derivatives,
            field=supplied_field, transition_order=order)
        assert np.all(np.isfinite(spectrum.ir_intensities_km_mol))
    unmasked = PairReducedField(omega, f3, zeros, np.zeros_like(f3), zeros, {})
    with pytest.raises(ValueError, match='unresolved'):
        unmasked.terms('a', (0, 1), (2, -1))
