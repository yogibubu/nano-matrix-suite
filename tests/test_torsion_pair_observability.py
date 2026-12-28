"""A two-angle coupling cannot be inferred from independent one-angle cuts."""
import numpy as np
import pytest
from matrix_architect.torsion_scan import audit_zaff_torsion_pair_observability


def cuts():
    return np.radians([[0,0],[60,0],[120,0],[180,0],[0,60],[0,120],[0,180]])


def test_single_angle_cuts_hide_one_mixed_coefficient():
    report=audit_zaff_torsion_pair_observability(cuts(),reference_phases_radian=[0,0],
        prediction_phases_radian=np.radians([[270,270]]),
        candidate_phases_radian=np.radians([[0,270],[180,180],[120,120]]))
    assert (report.rank,report.parameter_count,report.nullity)==(16,17,1)
    assert not report.prediction_identified
    np.testing.assert_allclose(report.recommended_phase_radian,[np.pi,np.pi])
    assert report.augmented_rank==17


def test_one_joint_training_point_closes_the_observed_model():
    phase=np.vstack((cuts(),[np.pi,np.pi]))
    report=audit_zaff_torsion_pair_observability(phase,reference_phases_radian=[0,0],
        prediction_phases_radian=np.radians([[270,270],[30,70]]))
    assert report.nullity==0
    assert report.prediction_identified
    assert report.recommended_phase_radian is None


def test_unseen_coupling_vanishes_on_the_cuts_including_derivatives():
    a,b=cuts().T
    np.testing.assert_allclose((1-np.cos(a))*(1-np.cos(b)),0.,atol=1e-15)
    np.testing.assert_allclose(np.sin(a)*(1-np.cos(b)),0.,atol=1e-15)
    np.testing.assert_allclose((1-np.cos(a))*np.sin(b),0.,atol=1e-15)
    report=audit_zaff_torsion_pair_observability(cuts(),reference_phases_radian=[0,0],
        prediction_phases_radian=np.radians([[270,0],[0,270]]))
    assert report.prediction_identified


def test_phase_origin_and_period_do_not_change_observability():
    origin=np.array([.42,-1.28]);p=cuts()+origin+2*np.pi
    report=audit_zaff_torsion_pair_observability(p,reference_phases_radian=origin,
        prediction_phases_radian=[origin+np.radians([270,270])])
    assert report.nullity==1
    assert not report.prediction_identified
    with pytest.raises(ValueError,match='shape'):
        audit_zaff_torsion_pair_observability([1,2],reference_phases_radian=origin)


def test_coupled_fit_recovers_energy_and_transverse_angular_gradients():
    from matrix_architect.torsion_scan import fit_zaff_torsion_pair_residual
    phase=np.vstack((cuts(),[np.pi,np.pi]));a,b=phase.T
    energy=.004*np.cos(a)+.003*np.sin(3*b)+.002*(1-np.cos(a))*(1-np.cos(b))+4.
    grad=np.column_stack((-.004*np.sin(a)+.002*np.sin(a)*(1-np.cos(b)),
        .009*np.cos(3*b)+.002*(1-np.cos(a))*np.sin(b)))
    fit=fit_zaff_torsion_pair_residual(phase,energy,np.zeros(len(phase)),grad,np.zeros_like(phase),reference_phases_radian=[0,0])
    point=np.array([[.37,1.71],[.37+2*np.pi,1.71]])
    e,g=fit.energy_and_angular_gradient(point)
    expected=.004*np.cos(.37)+.003*np.sin(3*1.71)+.002*(1-np.cos(.37))*(1-np.cos(1.71))+4.
    np.testing.assert_allclose(e,expected,atol=1e-12)
    np.testing.assert_allclose(g[0],g[1],atol=1e-12)
    assert fit.energy_rmse_hartree < 1e-12


def test_regularization_does_not_justify_an_unobserved_coupling():
    from matrix_architect.torsion_scan import fit_zaff_torsion_pair_residual
    p=cuts()
    with pytest.raises(ValueError,match='unidentified'):
        fit_zaff_torsion_pair_residual(p,np.zeros(7),np.zeros(7),np.zeros_like(p),np.zeros_like(p),reference_phases_radian=[0,0],regularization=1.)


def test_noninteger_frequencies_cannot_break_periodicity():
    with pytest.raises(ValueError,match='integer'):
        audit_zaff_torsion_pair_observability(cuts(),reference_phases_radian=[0,0],harmonics=(1,2.5),coupling_harmonics=(1,))


def test_total_order_three_mixed_response_is_closed_by_joint_completion():
    old=np.vstack((cuts(),[np.pi,np.pi]))
    kwargs=dict(reference_phases_radian=[0,0],coupling_harmonics=(1,2),maximum_coupling_order=3)
    a=audit_zaff_torsion_pair_observability(old,**kwargs)
    assert (a.rank,a.parameter_count)==(22,25)
    completed=np.vstack((old,np.radians([[240,240],[240,120]])))
    b=audit_zaff_torsion_pair_observability(completed,**kwargs)
    assert (b.rank,b.parameter_count)==(25,25)


def test_sampling_completion_respects_budget_and_does_not_consume_qm_values():
    from matrix_architect.torsion_scan import select_zaff_torsion_pair_training_phases
    import itertools
    start=np.vstack((cuts(),[np.pi,np.pi]))
    candidates=np.radians(list(itertools.product(range(0,360,60),repeat=2)))
    kwargs=dict(reference_phases_radian=[0,0],coupling_harmonics=(1,2),maximum_coupling_order=3)
    limited=select_zaff_torsion_pair_training_phases(start,candidates,maximum_additional_points=0,**kwargs)
    assert not limited.complete
    complete=select_zaff_torsion_pair_training_phases(start,candidates,maximum_additional_points=2,minimum_additional_points=2,**kwargs)
    assert complete.complete
    assert (complete.initial_rank,complete.final_rank,complete.parameter_count)==(22,25,25)
    np.testing.assert_allclose(np.degrees(complete.selected_phases_radian[0]),[240,240])
    assert len(complete.selected_phases_radian)==2


def test_coupled_order_three_fit_has_correct_mixed_energy_and_derivatives():
    from matrix_architect.torsion_scan import fit_zaff_torsion_pair_residual
    phase=np.vstack((cuts(),np.radians([[180,180],[240,240],[240,120]])))
    a,b=phase.T
    e=.002*np.cos(a)*np.sin(2*b)+.004*np.sin(2*a)*np.cos(b)
    g=np.column_stack((-.002*np.sin(a)*np.sin(2*b)+.008*np.cos(2*a)*np.cos(b),
        .004*np.cos(a)*np.cos(2*b)-.004*np.sin(2*a)*np.sin(b)))
    f=fit_zaff_torsion_pair_residual(phase,e,np.zeros(len(phase)),g,np.zeros_like(g),reference_phases_radian=[0,0],coupling_harmonics=(1,2),maximum_coupling_order=3)
    probe=np.array([[.72,-1.1]]);energy,gradient=f.energy_and_angular_gradient(probe);u,v=probe[0]
    np.testing.assert_allclose(energy,[.002*np.cos(u)*np.sin(2*v)+.004*np.sin(2*u)*np.cos(v)],atol=1e-12)
    np.testing.assert_allclose(gradient,[[-.002*np.sin(u)*np.sin(2*v)+.008*np.cos(2*u)*np.cos(v),.004*np.cos(u)*np.cos(2*v)-.004*np.sin(2*u)*np.sin(v)]],atol=1e-12)



def test_selection_recovers_mixed_response_without_validation_input():
    from matrix_architect.torsion_scan import select_zaff_torsion_pair_residual
    p=np.random.default_rng(241).uniform(-np.pi,np.pi,(24,2));a,b=p.T
    e=.003*(1-np.cos(a))*(1-np.cos(b))+.002*np.sin(a)
    g=np.column_stack((.003*np.sin(a)*(1-np.cos(b))+.002*np.cos(a),
        .003*(1-np.cos(a))*np.sin(b)))
    result=select_zaff_torsion_pair_residual(p,e,np.zeros(len(e)),g,np.zeros_like(g),reference_phases_radian=[0,0])
    assert result.fit.harmonics==(1,)
    assert result.fit.coupling_harmonics==(1,)
    assert result.cross_validation_rmse_hartree < 1.e-14
    assert sum(x.get('selected',False) for x in result.candidates)==1


def test_selection_rejects_unobserved_candidates_even_when_full_data_have_rank():
    from matrix_architect.torsion_scan import select_zaff_torsion_pair_residual
    p=np.vstack((cuts(),[np.pi,np.pi]))
    result=select_zaff_torsion_pair_residual(p,np.zeros(8),np.zeros(8),np.zeros_like(p),np.zeros_like(p),reference_phases_radian=[0,0])
    candidate=next(x for x in result.candidates if x['harmonics']==(1,2,3) and x['coupling_harmonics']==(1,))
    assert not candidate['eligible']
    assert 'unidentified' in candidate['reason']
    assert result.fit.harmonics==(1,)
    assert result.fit.coupling_harmonics==()


def test_independent_rotors_do_not_require_identical_fourier_supports():
    from matrix_architect.torsion_scan import select_zaff_torsion_pair_residual
    phase = np.random.default_rng(821).uniform(-np.pi, np.pi, (18, 2))
    a, b = phase.T
    energy = .003*np.cos(3*a) + .002*np.sin(b)
    gradient = np.column_stack((-.009*np.sin(3*a), .002*np.cos(b)))
    selection = select_zaff_torsion_pair_residual(
        phase, energy, np.zeros(len(phase)), gradient, np.zeros_like(phase),
        reference_phases_radian=[0., 0.], independent_axis_harmonics=True)
    assert selection.fit.axis_harmonics == ((3,), (1,))
    assert len(selection.fit.coefficients_hartree) == 5
    assert selection.cross_validation_rmse_hartree < 1.e-14
    probe = np.array([[.41, -.72], [.41+2*np.pi, -.72]])
    e, g = selection.fit.energy_and_angular_gradient(probe)
    np.testing.assert_allclose(e, .003*np.cos(3*probe[:, 0])+.002*np.sin(probe[:, 1]), atol=1.e-13)
    np.testing.assert_allclose(g[0], g[1], atol=1.e-13)


def test_axis_support_is_validated_before_rank_or_fit():
    from matrix_architect.torsion_scan import fit_zaff_torsion_pair_residual
    phase = cuts()
    with pytest.raises(ValueError, match='union'):
        fit_zaff_torsion_pair_residual(
            phase, np.zeros(7), np.zeros(7), np.zeros_like(phase), np.zeros_like(phase),
            reference_phases_radian=[0, 0], harmonics=(1, 2, 3),
            coupling_harmonics=(), axis_harmonics=((3,), (1,)))
    with pytest.raises(ValueError, match='coupled harmonics'):
        audit_zaff_torsion_pair_observability(
            phase, reference_phases_radian=[0, 0], harmonics=(1, 3),
            coupling_harmonics=(1,), axis_harmonics=((3,), (1,)))
