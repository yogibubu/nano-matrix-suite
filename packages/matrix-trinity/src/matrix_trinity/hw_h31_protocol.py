"""KeyMaker contract for perturbative HW/H31; PDVCI is a separate reference."""
from copy import deepcopy
from types import MappingProxyType
from .rovibrational_protocol import _digest, _hash, _host, _finite, _protocol

PROTOCOL_ID='trinity-perturbative-hw-h31.v1'
IDENTITIES=('geometry','atom_order','masses','potential','dipole','acquisition',
            'frame','phase_convention','rectilinear_jet','curvilinear_jet','contact_partition')
ACCEPTANCE=MappingProxyType(dict(algebra_relative=1e-10,watson_operator_cm=1e-4,
    HW_absolute=1e-6,HW_relative=1e-4,H31_absolute_cm=1e-6,H31_relative=1e-5,
    frequency_cm=1e-4,amplitude_absolute_D=1e-9,amplitude_relative=5e-4))


def freeze_hw_h31_plan(request):
    if request.get('schema')!='matrix.trinity.perturbative_hw_h31_request.v1':
        raise ValueError('unsupported perturbative HW/H31 request')
    protocol=_protocol(PROTOCOL_ID,request.get('protocol_sha256'))
    if set(request.get('identities',{}))!=set(IDENTITIES) or not all(_hash(v) for v in request['identities'].values()):
        raise ValueError('common field, both coordinate jets, phases and contact partition must be content bound')
    fixed=dict(method='perturbative',hamiltonian_order=2,amplitude_order=2,
        H31_outputs=['bare','induced','pre_second_elimination','retained'],
        resonances='retain_internal_denominators',normalization='both_endpoints_through_order_two',
        HW_reference='same_order_rotationless_band_and_uncoupled_rotor',
        source_force_retained=True,fourth_map_force_contraction_retained=True,
        complete_metric_and_measure=True,PDVCI_role='independent_reference_only')
    for key,value in fixed.items():
        if request.get(key)!=value or isinstance(value,bool) and request.get(key) is not value:
            raise ValueError('perturbative HW/H31 invariant violated: '+key)
    if request.get('denominator_convention') not in ('harmonic_angular_polynomial','exact_equilibrium_rotor'):
        raise ValueError('declare the denominator and angular reduction convention')
    if request.get('reference_qualification') not in ('qualified_stationary','explicit_force_retained_bare_taylor'):
        raise ValueError('declare reference qualification; field assembly is not stationary VPT2 qualification')
    targets=request.get('targets')
    if not isinstance(targets,list) or not targets or any(not isinstance(t,str) or not t for t in targets) or len(set(targets))!=len(targets):
        raise ValueError('explicit unique transitions and H31 channels required')
    resource=request.get('resource_plan',{})
    if (resource.get('allowed_hosts')!=['MAC-STUDIO','Oracle'] or resource.get('new_qm_jobs')!=0
            or resource.get('checkpoint_policy')!='resume_verified_completed_work'
            or type(resource.get('maximum_stages')) is not int or resource['maximum_stages']<1):
        raise ValueError('finite remote-only checkpointed plan required; no implicit QM enrichment')
    controls=resource.get('controls',{})
    if set(controls)!=set(('metric_derivatives','retained_polyad','phase_tracking')) or any(not isinstance(v,list) or not v for v in controls.values()):
        raise ValueError('freeze derivative, polyad and phase controls before numerical qualification')
    plan=dict(schema='matrix.trinity.perturbative_hw_h31_plan.v1',protocol_id=PROTOCOL_ID,
        protocol_sha256=protocol.sha256,request=deepcopy(request),acceptance=dict(ACCEPTANCE))
    plan['plan_sha256']=_digest(plan)
    return plan


def qualify_hw_h31(plan,evidence):
    """Qualify coefficient numerics separately from perturbative model accuracy."""
    frozen=deepcopy(plan);fingerprint=frozen.pop('plan_sha256',None)
    if fingerprint!=_digest(frozen) or frozen.get('acceptance')!=ACCEPTANCE:
        raise ValueError('frozen perturbative plan changed')
    _protocol(PROTOCOL_ID,plan.get('protocol_sha256'))
    if (evidence.get('schema')!='matrix.trinity.perturbative_hw_h31_evidence.v1'
            or evidence.get('plan_sha256')!=fingerprint
            or evidence.get('identities')!=plan['request']['identities']):
        raise ValueError('coefficient evidence belongs to a different plan or molecular field')
    _host(evidence.get('execution',{}))
    required=('finite_virtual_closure_complete','bare_and_induced_reported','both_endpoint_normalization',
        'no_internal_denominator_divided','same_field_two_charts','signed_phase_transport',
        'closed_coefficient_equations_verified','PDVCI_not_used_to_define_coefficients')
    failures=[k for k in required if evidence.get(k) is not True]
    for k,limit in [('algebra_relative_error',ACCEPTANCE['algebra_relative']),
                    ('watson_operator_error_cm',ACCEPTANCE['watson_operator_cm'])]:
        if _finite(evidence.get(k),k)>limit:failures.append(k)
    seen=set()
    for record in evidence.get('controls',[]):
        chart=record.get('chart');axis=record.get('axis')
        if chart not in ('rectilinear','curvilinear') or axis not in plan['request']['resource_plan']['controls']:
            raise ValueError('undeclared coordinate/control')
        if record.get('setting') not in plan['request']['resource_plan']['controls'][axis]:
            raise ValueError('unplanned control setting')
        if (chart,axis) in seen:raise ValueError('duplicate coefficient control')
        seen.add((chart,axis))
        for key,absolute,relative in [('HW',ACCEPTANCE['HW_absolute'],ACCEPTANCE['HW_relative']),
                ('H31_cm',ACCEPTANCE['H31_absolute_cm'],ACCEPTANCE['H31_relative'])]:
            scale=_finite(record.get(key+'_scale'),key+'_scale')
            if _finite(record.get(key+'_difference'),key+'_difference')>absolute+relative*scale:
                failures.append(chart+'/'+axis+'/'+key)
    expected={(chart,axis) for chart in ('rectilinear','curvilinear') for axis in plan['request']['resource_plan']['controls']}
    failures.extend('/'.join(k) for k in sorted(expected-seen))
    # A correct coefficient and a converged variational reference are distinct
    # certificates. No boolean supplied by a caller can promote this result.
    return dict(schema='matrix.trinity.perturbative_hw_h31_qualification.v1',
        protocol_id=PROTOCOL_ID,protocol_sha256=plan['protocol_sha256'],plan_sha256=fingerprint,
        evidence_sha256=_digest(evidence),coefficient_numerics_accepted=not failures,
        molecular_intensity_accepted=False,PDVCI_role='independent_reference_only',failures=failures)
