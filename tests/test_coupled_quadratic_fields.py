"""AH/VH operator transport retains forces, mixed terms and saddle curvatures."""
import numpy as np
import pytest
from matrix_trinity.vibronic_harmonic import ESALCHarmonicState
from matrix_trinity.coupled_quadratic_fields import prepare_common_quadratic_operators
from matrix_trinity.common_quadratic_modes import common_quadratic_coefficients,quadratic_operator_coefficients
from matrix_gf.harmonic import CM_PER_HARTREE


def test_common_operator_reconstructs_an_ah_potential_away_from_its_minimum():
    initial=ESALCHarmonicState(np.array([[.003,.0002],[.0002,.004]]),
        np.array([[1.,.04],[.04,.8]]),np.array([.1,-.2]),'frozen',np.array([1e-5,-2e-5]))
    final=ESALCHarmonicState(np.array([[-.0005,.0001],[.0001,.0012]]),
        np.array([[1.1,.1],[.1,.9]]),np.array([.3,.5]),'frozen',np.array([5e-5,2e-5]))
    packet=prepare_common_quadratic_operators(initial,[final],electronic_gaps_cm=[35000.],labels=['excited'],pes_model='AH')
    q=np.array([.3,-.4]);native=initial.reference_esalc+packet['dimensionless_to_esalc']@q-final.reference_esalc
    expected=35000.+(.5*native@final.force_constants_hartree@native+final.gradient_hartree@native)*CM_PER_HARTREE
    field=packet['final'][0]
    actual=field['constant_cm']+field['linear_cm']@q+.5*q@field['potential_cm']@q
    assert actual==pytest.approx(expected,abs=1e-9)
    assert np.min(np.linalg.eigvalsh(field['potential_cm']))<0
    assert packet['spectral_qualification'] is False
    assert field['kinetic_cm'][0,1]!=0
    with pytest.raises(ValueError,match='stable positive'):
        common_quadratic_coefficients(final,packet['initial_frequencies_cm'])


def test_independent_harmonic_api_retains_its_stability_gate():
    stable=ESALCHarmonicState(np.diag([.01,.02]),np.eye(2),np.zeros(2),'frozen')
    for a,b in zip(common_quadratic_coefficients(stable,[100.,200.]),quadratic_operator_coefficients(stable,[100.,200.])):
        np.testing.assert_equal(a,b)
    wrong=ESALCHarmonicState(np.eye(2),np.diag([-1.,1.]),np.zeros(2),'frozen')
    with pytest.raises(ValueError,match='positive kinetic'):
        quadratic_operator_coefficients(wrong,[100.,200.])


def test_adiabatic_shift_uses_minimum_positions_and_initial_curvature():
    initial=ESALCHarmonicState(np.diag([.01,.02]),np.eye(2),np.zeros(2),'frozen')
    final=ESALCHarmonicState(np.diag([.03,.005]),np.diag([.8,1.2]),
        np.array([.2,-.3]),'frozen',np.zeros(2))
    packet=prepare_common_quadratic_operators(initial,[final],electronic_gaps_cm=[35000.],
        labels=['bright'],pes_model='AS')
    f=packet['final'][0];mapping=packet['dimensionless_to_esalc']
    delta=np.linalg.solve(mapping,final.reference_esalc-initial.reference_esalc)
    np.testing.assert_allclose(f['potential_cm'],packet['initial']['potential_cm'],atol=1e-10)
    np.testing.assert_allclose(f['kinetic_cm'],packet['initial']['kinetic_cm'],atol=1e-10)
    np.testing.assert_allclose(f['linear_cm'],-f['potential_cm']@delta,atol=1e-9)
    # The planar minima, rather than a vertical excited gradient, fix AS.
    q=delta+np.array([.1,.2]);native=mapping@q-final.reference_esalc
    expected=35000.+.5*native@initial.force_constants_hartree@native*CM_PER_HARTREE
    actual=f['constant_cm']+f['linear_cm']@q+.5*q@f['potential_cm']@q
    assert actual==pytest.approx(expected,abs=1e-9)
    mixed=prepare_common_quadratic_operators(initial,[final,final],
        electronic_gaps_cm=[35000.,36000.],labels=['bright','auxiliary'],pes_model='AS',
        adiabatic_shift_states=['bright'])
    np.testing.assert_allclose(mixed['final'][0]['potential_cm'],packet['initial']['potential_cm'])
    assert not np.allclose(mixed['final'][1]['potential_cm'],packet['initial']['potential_cm'])
