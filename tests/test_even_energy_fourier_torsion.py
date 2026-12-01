"""Even Fourier torsions use angular energies, not an inferred local barrier."""
import numpy as np
import pytest
from matrix_architect.torsion_scan import fit_zaff_torsion_fourier


def energy(phi):return .003*(1-np.cos(3*phi))+.0002*(1-np.cos(6*phi))


def test_three_energy_points_determine_two_cosines_and_predict_checks():
    angles=np.deg2rad([0.,30.,60.]);fit=fit_zaff_torsion_fourier(angles,energy(angles),
        coordinate_scale_dq_dphi=1.,harmonics=(3,6),reflection_even=True)
    checks=np.deg2rad([15.,45.])
    np.testing.assert_allclose([fit.energy(x) for x in checks],energy(checks),atol=1e-16)
    np.testing.assert_allclose(fit.cosine_coefficients,[-.003,-.0002],atol=1e-16)
    np.testing.assert_array_equal(fit.sine_coefficients,[0.,0.])
    assert abs(fit.energy(0.))<1e-17
    assert fit.local_quadratic==pytest.approx(9*.003+36*.0002)
    assert fit.local_quartic==pytest.approx(-81*.003-1296*.0002)


def test_default_phase_flexible_fit_retains_sines():
    angles=np.linspace(0.,2*np.pi,25);values=energy(angles)+.0001*np.sin(3*angles)
    fit=fit_zaff_torsion_fourier(angles,values,coordinate_scale_dq_dphi=1.,harmonics=(3,6))
    np.testing.assert_allclose([fit.energy(x) for x in angles],values,atol=1e-16)
    assert fit.sine_coefficients[0]==pytest.approx(.0001)


def test_parity_and_derivative_constraint_are_explicit():
    angles=np.deg2rad([0.,30.,60.])
    with pytest.raises(ValueError,match='boolean'):
        fit_zaff_torsion_fourier(angles,energy(angles),coordinate_scale_dq_dphi=1.,reflection_even='yes')
    with pytest.raises(ValueError,match='energy-only'):
        fit_zaff_torsion_fourier(angles,energy(angles),coordinate_scale_dq_dphi=1.,reflection_even=True,local_derivatives=(1.,2.,3.))
