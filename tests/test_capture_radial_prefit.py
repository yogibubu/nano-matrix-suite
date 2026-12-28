"""Radial prefit E/G consistency, native parity and role isolation."""
import numpy as np
import pytest
from matrix_engines.capture_radial_forms import radial_value_derivative
from matrix_engines.exppe_gaussian import BOHR_ANGSTROM
from matrix_kinetics.capture_radial_prefit import fit_radial_profile, evaluate_radial_profile


def test_exp46_matches_existing_native_contact_expression():
    from matrix_zaff.radial import ContactCapturePotential
    native=ContactCapturePotential(0.,0.,0.,0.,2.8,2.8,1.3,.01,.004,.002)
    r=np.array([2.8,3.1,3.7,4.8,6.8])
    e,d=radial_value_derivative('exp-4-6',r,[1.3,.01,.004,.002],reference_angstrom=2.8)
    np.testing.assert_allclose(e,[native.derivatives(q).energy for q in r],atol=1.e-16,rtol=0)
    np.testing.assert_allclose(d,[native.derivatives(q).first for q in r],atol=1.e-16,rtol=0)


@pytest.mark.parametrize('form,parameters',[
    ('exppe',[.002,3.1,12.]),('double-exponential',[.002,3.1,12.,6.]),
    ('exp-4-6',[1.3,.01,.004,.002])])
def test_radial_energy_and_gradient_are_one_scalar(form,parameters):
    r=np.array([2.8,3.1,3.7,4.8,6.8]);h=1.e-5
    e,d=radial_value_derivative(form,r,parameters,reference_angstrom=2.8)
    plus=radial_value_derivative(form,r+h,parameters,reference_angstrom=2.8)[0]
    minus=radial_value_derivative(form,r-h,parameters,reference_angstrom=2.8)[0]
    np.testing.assert_allclose((plus-minus)/(2*h),d,atol=2.e-10,rtol=0)


def test_exp46_positive_linear_amplitudes_recover_joint_radial_observations():
    r=np.array([2.8,3.1,3.7,4.8,6.8])
    e,d=radial_value_derivative('exp-4-6',r,[1.3,.01,.004,.002],reference_angstrom=2.8)
    model=fit_radial_profile(r,e,d*BOHR_ANGSTROM,form='exp-4-6',source_roles=['qm_training']*len(r))
    assert model['optimizer_converged']
    assert model['max_energy_error_hartree']<1.e-9
    assert model['max_radial_gradient_error_au']<1.e-9
    assert model['numerical']['linear_rank']==3
    assert not model['controls_used']
    np.testing.assert_allclose(evaluate_radial_profile(model,r)[0],e,atol=1.e-9,rtol=0)
    with pytest.raises(ValueError,match='finite interval'):
        evaluate_radial_profile(model,[r[0]-.01])
    with pytest.raises(ValueError,match='QM training'):
        fit_radial_profile(r,e,d*BOHR_ANGSTROM,form='exp-4-6',source_roles=['qm_validation']*len(r))
