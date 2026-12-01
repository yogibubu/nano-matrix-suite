from copy import deepcopy
import pytest
from matrix_core import load_keymaker_protocol_library
from matrix_trinity.hw_h31_protocol import (PROTOCOL_ID,IDENTITIES,
    freeze_hw_h31_plan,qualify_hw_h31)


@pytest.fixture(autouse=True)
def configured_oracle(monkeypatch):
    monkeypatch.setenv("MATRIX_ORACLE_COMPUTE_HOST", "oracle.example.invalid")


def case():
    request=dict(schema='matrix.trinity.perturbative_hw_h31_request.v1',
        protocol_sha256=load_keymaker_protocol_library().resolve(PROTOCOL_ID).sha256,
        identities={k:'a'*64 for k in IDENTITIES},method='perturbative',hamiltonian_order=2,amplitude_order=2,
        H31_outputs=['bare','induced','pre_second_elimination','retained'],
        resonances='retain_internal_denominators',normalization='both_endpoints_through_order_two',
        HW_reference='same_order_rotationless_band_and_uncoupled_rotor',
        source_force_retained=True,fourth_map_force_contraction_retained=True,
        complete_metric_and_measure=True,PDVCI_role='independent_reference_only',
        denominator_convention='exact_equilibrium_rotor',reference_qualification='explicit_force_retained_bare_taylor',
        targets=['fundamental','fundamental-overtone H31'],resource_plan=dict(
            allowed_hosts=['MAC-STUDIO','Oracle'],new_qm_jobs=0,maximum_stages=3,
            checkpoint_policy='resume_verified_completed_work',controls=dict(
                metric_derivatives=['fine'],retained_polyad=['closed'],phase_tracking=['matched'])))
    plan=freeze_hw_h31_plan(request)
    ev=dict(schema='matrix.trinity.perturbative_hw_h31_evidence.v1',plan_sha256=plan['plan_sha256'],
        identities=request['identities'],execution=dict(hostname='oracle.example.invalid',hardware_model=''),
        finite_virtual_closure_complete=True,bare_and_induced_reported=True,both_endpoint_normalization=True,
        no_internal_denominator_divided=True,same_field_two_charts=True,signed_phase_transport=True,
        closed_coefficient_equations_verified=True,PDVCI_not_used_to_define_coefficients=True,
        algebra_relative_error=1e-13,watson_operator_error_cm=1e-7,controls=[])
    for c in ['rectilinear','curvilinear']:
        for axis,settings in request['resource_plan']['controls'].items():
            ev['controls'].append(dict(chart=c,axis=axis,setting=settings[0],
                HW_scale=1.,HW_difference=1e-9,H31_cm_scale=.1,H31_cm_difference=1e-9))
    return request,plan,ev


def test_coefficient_qualification_is_not_molecular_accuracy():
    _,p,e=case();out=qualify_hw_h31(p,e)
    assert out['coefficient_numerics_accepted']
    assert out['molecular_intensity_accepted'] is False
    assert out['PDVCI_role']=='independent_reference_only'


@pytest.mark.parametrize('key,value',[
    ('method','variational'),('PDVCI_role','coefficient_definition'),
    ('resonances','floor_denominators'),('source_force_retained',False),
    ('normalization','ket_only'),('fourth_map_force_contraction_retained',False)])
def test_wrong_theory_or_bookkeeping_is_rejected(key,value):
    r,_,_=case();r[key]=value
    with pytest.raises(ValueError):freeze_hw_h31_plan(r)


@pytest.mark.parametrize('mutation',['plan','laptop','field','unplanned','duplicate'])
def test_plan_field_and_execution_are_immutable(mutation):
    _,p,e=case()
    if mutation=='plan':p['acceptance']['HW_relative']=1.
    if mutation=='laptop':e['execution']=dict(hostname='MacBook.local',hardware_model='Mac14,9')
    if mutation=='field':e['identities']=dict(e['identities'],potential='b'*64)
    if mutation=='unplanned':e['controls'][0]['setting']='ad hoc'
    if mutation=='duplicate':e['controls'].append(deepcopy(e['controls'][0]))
    with pytest.raises(ValueError):qualify_hw_h31(p,e)


def test_missing_control_or_wrong_closed_equations_never_pass():
    _,p,e=case();e['controls'].pop();e['closed_coefficient_equations_verified']=False
    assert not qualify_hw_h31(p,e)['coefficient_numerics_accepted']
