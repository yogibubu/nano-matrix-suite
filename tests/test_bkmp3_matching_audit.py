"""Independent limits for finite-core action and multimode overlap controls."""
from pathlib import Path
import sys
import numpy as np
import pytest

BENCHMARK=Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'
sys.path.insert(0,str(BENCHMARK))
from audit_bkmp3_matching import finite_core_fit,segment_action,complex_coupling_model,kinetic_scale_cm


def test_finite_core_fit_recovers_a_known_quartic_without_derivative_refinement():
    center=.23
    def potential(x):
        z=np.asarray(x)-center
        return 4200-3000*z*z+230*z**3+780*z**4
    polynomial,control=finite_core_fit(potential,center,.14)
    assert control['maximum_holdout_cm']<2e-12
    np.testing.assert_allclose(control['second_third_fourth'],[-6000,1380,18720],rtol=1e-9)
    np.testing.assert_allclose(polynomial(np.array([.1,.2,.3])),potential(np.array([.1,.2,.3])),atol=2e-12)


@pytest.mark.parametrize('deficit',[1.,30.,100.])
def test_segment_action_has_the_exact_inverted_parabola_limit(deficit):
    top=4300.;B=1200.;K=kinetic_scale_cm()
    def potential(x):return top-B*B*np.asarray(x)**2/(2*K)
    radius=1.2*np.sqrt(2*K*deficit)/B
    theta=segment_action(potential,top-deficit,-radius,radius)
    assert theta==pytest.approx(np.pi*deficit/B,rel=2e-9,abs=2e-10)


def test_cubic_overlap_is_even_under_reflection_of_the_same_potential():
    controls=[]
    for sign in [-1,1]:
        _,c=finite_core_fit(lambda x:4000-2500*np.asarray(x)**2+sign*190*np.asarray(x)**3+800*np.asarray(x)**4,0.,.1)
        controls.append(c)
    np.testing.assert_allclose(controls[0]['common_classical_A_B_C_cm'],controls[1]['common_classical_A_B_C_cm'],rtol=1e-9)
    assert controls[0]['common_C_from_cubic_squared_cm']>0


def test_multimode_separable_limit_is_harmonic_and_has_no_resonant_block():
    c=complex_coupling_model(0.,0.)
    np.testing.assert_allclose(c['ground_QNF_A_B_C_cm'],[4900.,1200.,0.],atol=1e-10)
    assert c['maximum_resonant_matrix_element_cm']==0
    np.testing.assert_allclose(c['resonant_to_diagonal_local_partition_ratio'],1.,atol=1e-13)


def test_zero_saddle_irc_curvature_does_not_imply_zero_nonseparable_information():
    plain=complex_coupling_model(0.,0.);coupled=complex_coupling_model(120.,0.)
    assert coupled['IRC_curvature_generating_cubics']==[0.,0.]
    assert max(abs(np.array(coupled['ground_QNF_A_B_C_cm'])-plain['ground_QNF_A_B_C_cm']))>.01
    assert coupled['absolute_rate_or_accuracy_claimed'] is False


def test_transverse_resonance_changes_the_local_trace_without_claiming_sct_inferiority():
    resonant=complex_coupling_model(120.,80.)
    assert resonant['maximum_resonant_matrix_element_cm']>1.
    ratio=resonant['resonant_to_diagonal_local_partition_ratio']
    assert max(abs(ratio-1.))>1e-6
    assert min(ratio)>=1.-1e-12
    assert resonant['bath_truncation_qualified'] is False


def test_segment_action_retains_the_same_nonunit_mass_in_both_comparisons():
    top=4300.;B=1200.;K=kinetic_scale_cm();mass=.36;depth=30.
    def potential(x):return top-B*B*np.asarray(x)**2/(2*K)
    radius=1.2*np.sqrt(2*K*depth)/B
    theta=segment_action(potential,top-depth,-radius,radius,lambda x:mass)
    assert theta==pytest.approx(np.sqrt(mass)*np.pi*depth/B,rel=2e-9)


def test_target_quartic_reactive_slice_is_checked_in_action_not_only_energy():
    from audit_bkmp3_matching import reactive_slice_action_control,BKMP3,MASS_H
    result=reactive_slice_action_control(BKMP3(),[MASS_H]*3,.18,'inverse_distance')
    assert result['field_holdout_cm']<10.
    assert result['maximum_relative_transmission_change']<.005
    assert result['action_control_passed'] is True
    assert 'not multidimensional' in result['scope']
