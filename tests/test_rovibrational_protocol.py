"""Negative publication-gate regressions, independent of a molecular solver."""
from copy import deepcopy
import pytest
from matrix_core import load_keymaker_protocol_library
from matrix_trinity.rovibrational_protocol import (
    KINETIC_PROTOCOL, INTENSITY_PROTOCOL, REQUIRED_IDENTITIES, REQUIRED_CONTROLS,
    freeze_native_kinetic_plan, qualify_native_kinetic, qualify_intensity_convergence,
)


@pytest.fixture(autouse=True)
def configured_oracle(monkeypatch):
    monkeypatch.setenv("MATRIX_ORACLE_COMPUTE_HOST", "oracle.example.invalid")


def inputs():
    library = load_keymaker_protocol_library()
    request = dict(schema='matrix.trinity.nonpolynomial_kinetic_plan_request.v1',
        protocol_sha256=library.resolve(KINETIC_PROTOCOL).sha256,
        identities={key: 'a'*64 for key in REQUIRED_IDENTITIES},
        kinetic_representation='exact_finite_sop', kinetic_owner='matrix_trinity.polyspherical_kinetic',
        source_force_retained=True, separate_scalar_added=False, joint_operator_transport=True,
        stochastic_whole_matrix_projection=False, vibrational_solver='pdvci',
        target_transitions=['weak', 'bright'], resource_plan=dict(
            allowed_hosts=['MAC-STUDIO', 'Oracle'], maximum_stages=6,
            checkpoint_policy='resume_verified_completed_work', new_qm_jobs=0,
            control_ladders={key: ['tight'] for key in REQUIRED_CONTROLS}))
    plan = freeze_native_kinetic_plan(request)
    execution = dict(hostname='oracle.example.invalid', hardware_model='')
    kinetic = dict(schema='matrix.trinity.nonpolynomial_kinetic_evidence.v1',
        plan_sha256=plan['plan_sha256'], identities=request['identities'], execution=execution,
        metric_relative_error=1e-13, inverse_jacobian_error=1e-13,
        log_volume_constant_range=1e-13, geometry_derivative_error=1e-10,
        weak_operator_relative_error=1e-13, frame_dipole_error_D=1e-13,
        independent_cartesian_reference=True, all_metric_blocks_checked=True)
    certificate = qualify_native_kinetic(plan, kinetic)
    baseline = dict(execution=execution, identities=request['identities'], checkpoint_sha256='b'*64,
        phase_alignment='common_state_transport', residual_operator='original_unexpanded_sop',
        source_eigen_residual_cm=1e-7, operator_projection_error_cm=1e-9,
        dipole_projection_error_D=1e-11, root_overlap_minimum=.9999,
        vibrational_solver='pdvci', control_axis='baseline', lines={
            'weak': dict(frequency_cm=1000., strength_D2=1e-8, amplitudes_D=[[1e-4, 0.]]),
            'bright': dict(frequency_cm=990., strength_D2=.01, amplitudes_D=[[.1, 0.]])})
    records = [baseline]
    for axis in REQUIRED_CONTROLS:
        row = deepcopy(baseline)
        row.update(control_axis=axis, control_setting_id='tight', control_certificate_sha256='c'*64)
        records.append(row)
    evidence = dict(schema='matrix.trinity.rovibrational_intensity_evidence.v1',
        plan_sha256=plan['plan_sha256'], identities=request['identities'],
        kinetic_qualification=certificate, records=records)
    return plan, kinetic, evidence, library.resolve(INTENSITY_PROTOCOL).sha256


def test_complete_source_bound_controls_pass_without_full_grid_or_full_space():
    plan, _, evidence, fingerprint = inputs()
    result = qualify_intensity_convergence(plan, evidence, protocol_sha256=fingerprint)
    assert result['numerical_model_accepted']
    assert not result['experimental_accuracy_certified']


def test_operator_algebra_alone_never_qualifies_molecular_intensities():
    plan, kinetic, evidence, fingerprint = inputs()
    assert qualify_native_kinetic(plan, kinetic)['kinetic_accepted']
    evidence['records'] = evidence['records'][:1]
    result = qualify_intensity_convergence(plan, evidence, protocol_sha256=fingerprint)
    assert not result['numerical_model_accepted']
    assert len(result['failures']) == len(REQUIRED_CONTROLS)


def test_candidate_mpo_residual_cannot_replace_original_operator_check():
    plan, _, evidence, fingerprint = inputs()
    evidence['records'][0]['residual_operator'] = 'compressed_candidate_mpo'
    result = qualify_intensity_convergence(plan, evidence, protocol_sha256=fingerprint)
    assert not result['numerical_model_accepted']


def test_stable_frequency_does_not_hide_a_weak_line_cancellation():
    plan, _, evidence, fingerprint = inputs()
    line = evidence['records'][1]['lines']['weak']
    line['amplitudes_D'] = [[2e-4, 0.]]
    line['strength_D2'] = 4e-8
    assert not qualify_intensity_convergence(plan, evidence, protocol_sha256=fingerprint)['numerical_model_accepted']


def test_fixed_strength_does_not_hide_inconsistent_amplitude_phase():
    plan, _, evidence, fingerprint = inputs()
    evidence['records'][1]['lines']['weak']['amplitudes_D'] = [[-1e-4, 0.]]
    assert not qualify_intensity_convergence(plan, evidence, protocol_sha256=fingerprint)['numerical_model_accepted']


@pytest.mark.parametrize('mutation', ['model', 'laptop', 'unplanned', 'budget', 'frozen_plan'])
def test_immutable_plan_and_execution_boundaries(mutation):
    plan, _, evidence, fingerprint = inputs()
    if mutation == 'model': evidence['records'][1]['identities'] = {'potential': 'd'*64}
    if mutation == 'laptop': evidence['records'][1]['execution'] = dict(hostname='MacBook.local', hardware_model='Mac14,9')
    if mutation == 'unplanned': evidence['records'][1]['control_setting_id'] = 'ad_hoc'
    if mutation == 'budget': evidence['records'].append(deepcopy(evidence['records'][-1]))
    if mutation == 'frozen_plan': plan['acceptance']['relative_strength'] = 1.
    with pytest.raises(ValueError):
        qualify_intensity_convergence(plan, evidence, protocol_sha256=fingerprint)


def test_certified_bound_can_avoid_recomputing_an_entire_spectrum():
    plan, _, evidence, fingerprint = inputs()
    record = evidence['records'][1]
    record.pop('lines')
    record.update(control_method='certified_response_bound', line_bounds={
        name: dict(frequency_cm=1e-6, strength_D2=1e-13, amplitude_D=1e-10)
        for name in plan['request']['target_transitions']})
    assert qualify_intensity_convergence(plan, evidence, protocol_sha256=fingerprint)['numerical_model_accepted']
