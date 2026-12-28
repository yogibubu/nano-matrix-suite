"""Independent explicit signed-mode equations and retained spectrum engines."""
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_trinity import (
    SignedModeField, SignedModeProperty, SignedModeWorkLimitError,
    SonicMomentumPropertyDerivatives, SonicPropertyDerivatives,
    SonicROAPropertySurfaces, solve_sonic_gvpt2, sonic_gvpt2_spectrum,
    sonic_gvpt2_spectra, sonic_gvpt2_spectrum_parallel,
)
from matrix_trinity.gvpt2_spectroscopy import (
    _curvilinear_basis_moments_by_order, _direct_polyad_exclusions,
)
from tests.test_trinity_reduced_transition_polynomials import _case
from tests.test_trinity_resonance_screening import _field


@pytest.mark.parametrize('modes,metric,momentum', [
    (2, False, False), (2, False, True), (2, True, False), (2, True, True),
    (3, True, False), (3, True, True),
])
def test_signed_modes_cold_hot_masked_and_three_quanta(modes, metric, momentum):
    rng, tensors, field, raw = _case(modes, metric)
    pad = lambda s: s + (0,) * (modes - 2)
    pairs = ((pad((1, 0)), pad((0, 2))), (pad((0, 0)), pad((1, 0))),
             (pad((0, 2)), pad((2, 0))))
    members = tuple(raw.states.index(s) for s in sorted({s for p in pairs for s in p}))
    result = SimpleNamespace(frequencies_cm=raw.frequencies_cm, states=raw.states,
        blocks=({'indices': members, 'direct_resonance_states': pairs,
                 'hamiltonian_cm': np.zeros((len(members),) * 2)},))
    arrays = tuple(rng.normal(size=(2,) + (modes,) * r) for r in (1, 2, 3))
    cls = SonicMomentumPropertyDerivatives if momentum else SonicPropertyDerivatives
    exclusions = _direct_polyad_exclusions(result)
    explicit = SignedModeProperty(SignedModeField(*tensors, exclusions), *arrays, momentum=momentum)
    retained = __import__('matrix_trinity.reduced_resonant_transitions', fromlist=['PairReducedField'])
    old = retained.PairReducedProperty(retained.PairReducedField(*tensors, exclusions), *arrays, momentum=momentum)
    targets = [pad(s) for s in ((1, 0), (2, 0), (3, 0), (1, 1), (2, 1), (4, 0))]
    if modes == 3:
        targets += [(1, 1, 1), (2, 1, 1)]
    for initial in (pad((0, 0)), pad((1, 0)), pad((0, 1)), pad((1, 1))):
        indices = tuple(raw.states.index(s) for s in targets)
        reference = _curvilinear_basis_moments_by_order(
            result, cls(*arrays), 2, field, initial_state=initial, momentum=momentum,
            explicit_formulas=False, final_indices=indices,
        )
        for final, index in zip(targets, indices, strict=True):
            value = explicit.moment(initial, final)
            np.testing.assert_allclose(value, np.asarray(reference)[:, index], atol=4e-12, rtol=4e-12)
            np.testing.assert_allclose(value, old.moment(initial, final), atol=4e-12, rtol=4e-12)


def test_signed_modes_never_call_retained_contraction_engines(monkeypatch):
    rng, tensors, _field0, _raw = _case(2, True)
    def forbidden(*args, **kwargs):
        raise AssertionError('the explicit equations delegated to a retained engine')
    import matrix_trinity.reduced_transition_polynomials as polynomial
    import matrix_trinity.reduced_resonant_transitions as pair
    monkeypatch.setattr(polynomial, '_hamiltonian_coefficients', forbidden)
    monkeypatch.setattr(polynomial, '_property_coefficients', forbidden)
    monkeypatch.setattr(pair, 'PairReducedField', forbidden)
    monkeypatch.setattr(pair, 'PairReducedProperty', forbidden)
    prop = SignedModeProperty(SignedModeField(*tensors),
        *(rng.normal(size=(3,) + (2,) * r) for r in (1, 2, 3)))
    assert np.all(np.isfinite(prop.moment((1, 0), (2, 0))))


def test_zero_resonant_numerator_is_collected_before_division():
    omega = np.array([1000., 2000.])
    f3 = np.zeros((2,) * 3)
    for index in ((0, 0, 1), (0, 1, 0), (1, 0, 0)):
        f3[index] = 1.
    g1 = np.zeros_like(f3)
    g1[0, 0, 1] = 1.
    zero = np.zeros((2,) * 4)
    field = SignedModeField(omega, f3, zero, g1, zero)
    prop = SignedModeProperty(field, np.ones((1, 2)), np.zeros((1, 2, 2)), np.zeros((1, 2, 2, 2)))
    assert np.all(np.isfinite(prop.moment((0, 0), (0, 1))))
    unresolved = SignedModeProperty(SignedModeField(omega, f3, zero, np.zeros_like(f3), zero),
        np.ones((1, 2)), np.zeros((1, 2, 2)), np.zeros((1, 2, 2, 2)))
    with pytest.raises(ValueError, match='unresolved'):
        unresolved.moment((0, 0), (0, 1))


def test_virtual_partition_shares_selector_without_delegating_property_contractions(monkeypatch):
    from itertools import permutations
    from matrix_trinity.reduced_resonant_transitions import PairReducedField, PairReducedProperty
    omega=np.array([500.,700.,1200.2]);f3=np.zeros((3,)*3);f4=np.zeros((3,)*4)
    for indices in permutations(range(3)):f3[indices]=1.6
    tensors=(omega,f3,f4,np.zeros_like(f3),f4)
    partition=PairReducedField(*tensors,{},fermi_shifts=((1,1,-1),))
    arrays=(np.array([[.1,.2,.3]]),np.zeros((1,3,3)),np.zeros((1,3,3,3)))
    initial,final=(0,0,2),(0,0,3)
    expected=PairReducedProperty(partition,*arrays).moment(initial,final)
    def forbidden(*args,**kwargs):
        raise AssertionError('signed-mode moments delegated to a retained property engine')
    monkeypatch.setattr(PairReducedProperty,'moment',forbidden)
    field=SignedModeField(*tensors,virtual_fermi_partition=partition)
    actual=SignedModeProperty(field,*arrays).moment(initial,final)
    np.testing.assert_allclose(actual,expected,atol=2e-11,rtol=2e-11)


def test_validation_frozen_inputs_and_work_limit():
    rng, tensors, _, _ = _case(2, True)
    field = SignedModeField(*tensors, maximum_word_paths=1)
    arrays = tuple(rng.normal(size=(1,) + (2,) * r) for r in (1, 2, 3))
    prop = SignedModeProperty(field, *arrays)
    with pytest.raises(SignedModeWorkLimitError):
        prop.moment((0, 0), (1, 0))
    with pytest.raises(ValueError, match='occupations'):
        prop.moment((0.0, 0), (1, 0))
    with pytest.raises(ValueError, match='positive'):
        SignedModeField([0, 1], *tensors[1:])
    field = SignedModeField(*tensors)
    prop = SignedModeProperty(field, *arrays)
    baseline = prop.moment((0, 0), (1, 0))
    with pytest.raises(TypeError):
        field.exclusions[(0, 0)] = frozenset({(1, 0)})
    arrays[0][:] = 0
    tensors[1][:] = 0
    np.testing.assert_array_equal(prop.moment((0, 0), (1, 0)), baseline)


@pytest.mark.parametrize('initial', ((0, 0), (0, 1)))
def test_public_backend_preserves_polyad_mixing_optical_properties_and_selection(initial):
    rng = np.random.default_rng(4137)
    omega = np.array([1000., 1980.])
    f3 = np.zeros((2,) * 3)
    for ix in ((0, 0, 1), (0, 1, 0), (1, 0, 0)):
        f3[ix] = 40.
    field = _field(omega, f3, np.zeros((2,) * 4))
    result = solve_sonic_gvpt2(field, max_quanta=2, resonance_policy='intensity')
    def surface(count, momentum=False):
        cls = SonicMomentumPropertyDerivatives if momentum else SonicPropertyDerivatives
        return cls(*(rng.normal(size=(count,) + (2,) * r) for r in (1, 2, 3)))
    options = dict(field=field, dipole=surface(3), polarizability=surface(6),
                   magnetic_dipole=surface(3, True),
                   roa_response=SonicROAPropertySurfaces(surface(9), surface(9), surface(27), 0.1),
                   initial_state=initial, transition_states=((0, 1),))
    expected = sonic_gvpt2_spectrum(result, **options, transition_backend='reduced')
    explicit = sonic_gvpt2_spectrum(result, **options)
    named = sonic_gvpt2_spectrum(result, **options, transition_backend='signed_modes')
    np.testing.assert_array_equal(named.dipole_moment_orders_au, explicit.dipole_moment_orders_au)
    for name in ('dipole_moments_au', 'ir_intensities_km_mol', 'magnetic_moments_au',
                 'polarizability_tensors_au', 'vcd_rotatory_strength_au', 'raman_strength_ang6',
                 'dipole_moment_orders_au', 'magnetic_moment_orders_au', 'ir_intensity_orders_km_mol',
                 'vcd_rotatory_strength_orders_au'):
        np.testing.assert_allclose(getattr(explicit, name), getattr(expected, name), atol=5e-10, rtol=5e-11)
    for name in ('isotropic_alpha_g', 'anisotropic_alpha_g', 'anisotropic_alpha_a',
                 'raman_activity', 'roa_activity', 'cid'):
        np.testing.assert_allclose(getattr(explicit.roa_scp_backscatter, name),
                                   getattr(expected.roa_scp_backscatter, name), atol=5e-10, rtol=5e-11)
    assert explicit.evaluated_states == expected.evaluated_states
    other = {k:v for k,v in options.items() if k != 'initial_state'}
    batch = sonic_gvpt2_spectra(result, initial_states=(initial,), workers=1,
                                transition_backend='signed_modes', **other)[0]
    parallel = sonic_gvpt2_spectrum_parallel(result, workers=1,
                                            transition_backend='signed_modes', **options)
    np.testing.assert_allclose(batch.dipole_moments_au, explicit.dipole_moments_au)
    np.testing.assert_allclose(parallel.dipole_moments_au, explicit.dipole_moments_au)
    with pytest.raises(ValueError, match='backend'):
        sonic_gvpt2_spectrum(result, field=field, dipole=options['dipole'], transition_backend='unknown')
    if initial == (0, 0):
        legacy = sonic_gvpt2_spectrum(result, dipole=options['dipole'], transition_order='first')
        checked = sonic_gvpt2_spectrum(result, dipole=options['dipole'], transition_order='first',
                                      transition_backend='reduced')
        np.testing.assert_array_equal(legacy.dipole_moments_au, checked.dipole_moments_au)


def test_signed_modes_multiple_worker_entry_points():
    rng = np.random.default_rng(5151)
    omega = np.array([1000., 1980.])
    field = _field(omega, np.zeros((2,)*3), np.zeros((2,)*4))
    result = solve_sonic_gvpt2(field, max_quanta=2)
    dipole = SonicPropertyDerivatives(*(rng.normal(size=(3,)+(2,)*rank) for rank in (1,2,3)))
    options = dict(field=field, dipole=dipole, transition_backend='signed_modes')
    initials = ((0,0),(1,0))
    serial = sonic_gvpt2_spectra(result, initial_states=initials, workers=1, **options)
    parallel = sonic_gvpt2_spectra(result, initial_states=initials, workers=2, **options)
    for a,b in zip(serial,parallel,strict=True):
        np.testing.assert_allclose(a.dipole_moment_orders_au,b.dipole_moment_orders_au,atol=1e-13)
    selected = sonic_gvpt2_spectrum_parallel(result, workers=2, **options)
    np.testing.assert_allclose(selected.dipole_moment_orders_au,serial[0].dipole_moment_orders_au,atol=1e-13)


def test_many_uncoupled_modes_cancel_spectator_normalization():
    n = 32
    omega = 731. + 1103. * np.arange(n)
    f3 = np.zeros((n,)*3)
    f4 = np.zeros((n,)*4)
    for i in range(n):
        f3[i,i,i] = 10. + i/10
        f4[i,i,i,i] = 5.
    first = np.zeros((1,n));first[0,0] = 1.
    prop = SignedModeProperty(SignedModeField(omega,f3,f4,np.zeros_like(f3),np.zeros_like(f4)),
                              first,np.zeros((1,n,n)),np.zeros((1,n,n,n)))
    ground = (0,)*n;final = (1,)+(0,)*(n-1)
    value = prop.moment(ground,final)[:,0]
    expected = [1/np.sqrt(2),0,np.sqrt(2)*(11*10**2-9*omega[0]*5)/(288*omega[0]**2)]
    np.testing.assert_allclose(value,expected,atol=2e-12,rtol=2e-12)
