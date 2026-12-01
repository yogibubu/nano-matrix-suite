"""Frozen KeyMaker plans and fail-closed molecular intensity qualification.

These gates consume owner-produced evidence; they do not run a solver or
promote a finite operator test into molecular convergence.
"""
import hashlib
import json
import math
from copy import deepcopy
from types import MappingProxyType

from matrix_numerics.compute_hosts import (
    configured_oracle_matches, configured_studio_matches, verify_compute_host,
)


KINETIC_PROTOCOL = 'trinity-nonpolynomial-kinetic.v1'
INTENSITY_PROTOCOL = 'trinity-rovibrational-intensity-convergence.v1'
REQUIRED_IDENTITIES = ('geometry', 'atom_order', 'masses', 'coordinates',
                       'frame', 'potential', 'dipole', 'acquisition')
REQUIRED_CONTROLS = ('variational_space', 'modal_quadrature', 'domain',
                     'dipole_representation', 'operator_representation')
ACCEPTANCE_V1 = MappingProxyType(dict(relative_strength=1e-3, absolute_strength_D2=1e-12,
                     relative_amplitude=5e-4, absolute_amplitude_D=1e-9,
                     frequency_cm=1e-4, source_eigen_residual_cm=1e-5,
                     minimum_root_overlap=0.99,
                     operator_projection_cm=1e-7, dipole_projection_D=1e-9))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _finite(value, name, *, nonnegative=True):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError('Missing finite numerical evidence: '+name)
    if nonnegative and value < 0:
        raise ValueError('Negative numerical evidence: '+name)
    return value


def _protocol(identifier, fingerprint):
    from matrix_core import load_keymaker_protocol_library
    protocol = load_keymaker_protocol_library().resolve(identifier)
    if fingerprint != protocol.sha256:
        raise ValueError('Frozen KeyMaker protocol fingerprint differs')
    return protocol


def compute_host_evidence():
    """Actual preflight; numerical owners call this before launching work."""
    verified = verify_compute_host()
    result = dict(hostname=verified['fqdn'], hardware_model=verified['hardware_model'])
    _host(result)
    return result


def _host(evidence):
    host, model = evidence.get('hostname', ''), evidence.get('hardware_model', '')
    if not (configured_oracle_matches(host) or (configured_studio_matches(host) and model == 'Mac15,14')):
        raise ValueError('Verified Oracle or MAC-STUDIO execution evidence required')


def freeze_native_kinetic_plan(request):
    """Freeze the scientific input and finite resource plan, never acceptance."""
    if request.get('schema') != 'matrix.trinity.nonpolynomial_kinetic_plan_request.v1':
        raise ValueError('Unsupported native kinetic plan request')
    protocol = _protocol(KINETIC_PROTOCOL, request.get('protocol_sha256'))
    identities = request.get('identities', {})
    if set(identities) != set(REQUIRED_IDENTITIES) or not all(_hash(x) for x in identities.values()):
        raise ValueError('Complete frozen molecular/operator/acquisition identities required')
    for key, expected in dict(kinetic_representation='exact_finite_sop', source_force_retained=True,
                              separate_scalar_added=False, joint_operator_transport=True,
                              kinetic_owner='matrix_trinity.polyspherical_kinetic',
                              stochastic_whole_matrix_projection=False).items():
        if request.get(key) != expected or isinstance(expected, bool) and request.get(key) is not expected:
            raise ValueError('Native kinetic invariant violated: '+key)
    if request.get('vibrational_solver') not in ('pdvci', 'tensor_variational'):
        raise ValueError('Declare PDVCI or tensor variational solver explicitly; they are not synonymous')
    targets = request.get('target_transitions')
    if not isinstance(targets, list) or not targets or any(not isinstance(x, str) or not x for x in targets) or len(set(targets)) != len(targets):
        raise ValueError('Explicit unique target transitions required')
    resource = request.get('resource_plan', {})
    if (resource.get('allowed_hosts') != ['MAC-STUDIO', 'Oracle']
            or type(resource.get('maximum_stages')) is not int or resource['maximum_stages'] < 1
            or resource.get('checkpoint_policy') != 'resume_verified_completed_work'
            or resource.get('new_qm_jobs') != 0):
        raise ValueError('Finite remote-only resource plan without implicit new QM required')
    ladders = resource.get('control_ladders', {})
    if set(ladders) != set(REQUIRED_CONTROLS) or any(not isinstance(v, list) or not v for v in ladders.values()):
        raise ValueError('Declare every control ladder before production; no ad hoc parameter search')
    result = dict(schema='matrix.trinity.nonpolynomial_kinetic_plan.v1', protocol_id=KINETIC_PROTOCOL,
                  protocol_sha256=protocol.sha256, request=deepcopy(request),
                  acceptance=dict(ACCEPTANCE_V1), molecular_accepted=False)
    result['plan_sha256'] = _digest(result)
    return result


def _plan(plan):
    copy = deepcopy(plan)
    fingerprint = copy.pop('plan_sha256', None)
    if fingerprint != _digest(copy) or copy.get('acceptance') != ACCEPTANCE_V1:
        raise ValueError('Frozen molecular plan changed in place')
    _protocol(KINETIC_PROTOCOL, copy.get('protocol_sha256'))
    return copy['request']


def qualify_native_kinetic(plan, evidence):
    """Qualify metric/measure/frame algebra independently of molecular states."""
    request = _plan(plan)
    if evidence.get('schema') != 'matrix.trinity.nonpolynomial_kinetic_evidence.v1':
        raise ValueError('Unsupported kinetic evidence schema')
    if evidence.get('identities') != request['identities'] or evidence.get('plan_sha256') != plan['plan_sha256']:
        raise ValueError('Kinetic evidence belongs to another frozen field/plan')
    _host(evidence.get('execution', {}))
    limits = dict(metric_relative_error=1e-10, inverse_jacobian_error=1e-10,
                  log_volume_constant_range=1e-10, geometry_derivative_error=1e-8,
                  weak_operator_relative_error=1e-10, frame_dipole_error_D=1e-10)
    failures = [key for key, limit in limits.items()
                if _finite(evidence.get(key), key) > limit]
    if evidence.get('independent_cartesian_reference') is not True:
        failures.append('independent_cartesian_reference')
    if evidence.get('all_metric_blocks_checked') is not True:
        failures.append('all_metric_blocks_checked')
    return dict(schema='matrix.trinity.nonpolynomial_kinetic_qualification.v1',
                protocol_id=KINETIC_PROTOCOL, protocol_sha256=plan['protocol_sha256'],
                plan_sha256=plan['plan_sha256'], evidence_sha256=_digest(evidence),
                kinetic_accepted=not failures, molecular_accepted=False, failures=failures)


def _line(line):
    frequency = _finite(line.get('frequency_cm'), 'frequency_cm', nonnegative=False)
    strength = _finite(line.get('strength_D2'), 'strength_D2')
    components = line.get('amplitudes_D')
    if not isinstance(components, list) or not components:
        raise ValueError('Resolved, phase-transported transition amplitudes required')
    amplitude = [complex(_finite(c[0], 'amplitude.real', nonnegative=False),
                         _finite(c[1], 'amplitude.imag', nonnegative=False)) for c in components]
    norm = sum(abs(c)**2 for c in amplitude)
    if abs(norm-strength) > 1e-14+1e-10*strength:
        raise ValueError('Line strength and normalized transition amplitudes disagree')
    return frequency, strength, amplitude


def qualify_intensity_convergence(plan, evidence, *, protocol_sha256):
    """Publication gate: source-checked states AND all observable controls pass.

    A source-operator residual or a certified response bound may replace a
    costly full-space control. Every substitute has its own content-hashed
    owner certificate; a bare ``passed`` flag is never numerical evidence.
    """
    request = _plan(plan)
    protocol = _protocol(INTENSITY_PROTOCOL, protocol_sha256)
    if evidence.get('schema') != 'matrix.trinity.rovibrational_intensity_evidence.v1':
        raise ValueError('Unsupported intensity evidence schema')
    if evidence.get('plan_sha256') != plan['plan_sha256'] or evidence.get('identities') != request['identities']:
        raise ValueError('Intensity evidence belongs to another frozen molecular model')
    if evidence.get('kinetic_qualification', {}).get('kinetic_accepted') is not True:
        raise ValueError('Independent native kinetic qualification must pass first')
    if evidence['kinetic_qualification'].get('plan_sha256') != plan['plan_sha256']:
        raise ValueError('Kinetic qualification belongs to another plan')
    certificate = evidence['kinetic_qualification']
    if (certificate.get('protocol_id') != KINETIC_PROTOCOL
            or certificate.get('protocol_sha256') != plan['protocol_sha256']
            or not _hash(certificate.get('evidence_sha256'))):
        raise ValueError('Kinetic qualification has no matching immutable owner identity')
    records = evidence.get('records', [])
    if len(records) > request['resource_plan']['maximum_stages']:
        raise ValueError('Frozen finite calculation budget exceeded')
    failures = []
    targets = set(request['target_transitions'])
    axes = set()
    baseline = None
    for record in records:
        _host(record.get('execution', {}))
        if record.get('vibrational_solver') not in ('pdvci', 'tensor_variational'):
            raise ValueError('Every numerical record must identify the actual vibrational solver')
        if record.get('identities') != request['identities']:
            raise ValueError('Cannot infer numerical convergence by changing the PES or DMS')
        if not _hash(record.get('checkpoint_sha256')):
            raise ValueError('Missing immutable state checkpoint fingerprint')
        if record.get('phase_alignment') != 'common_state_transport':
            raise ValueError('Upper/lower state phases and frame transport must agree')
        if record.get('residual_operator') != 'original_unexpanded_sop':
            failures.append('residual_not_checked_against_original_operator')
        for key, limit in (('source_eigen_residual_cm', ACCEPTANCE_V1['source_eigen_residual_cm']),
                           ('operator_projection_error_cm', ACCEPTANCE_V1['operator_projection_cm']),
                           ('dipole_projection_error_D', ACCEPTANCE_V1['dipole_projection_D'])):
            if _finite(record.get(key), key) > limit:
                failures.append(key)
        if _finite(record.get('root_overlap_minimum'), 'root_overlap_minimum') < ACCEPTANCE_V1['minimum_root_overlap']:
            failures.append('root_or_polyad_tracking')
        axis = record.get('control_axis')
        if axis != 'baseline':
            if axis not in REQUIRED_CONTROLS:
                raise ValueError('Unknown independent convergence axis')
            if record.get('control_setting_id') not in request['resource_plan']['control_ladders'][axis]:
                raise ValueError('Control was not in the frozen calculation ladder')
        if record.get('control_method', 'independent_refinement') == 'certified_response_bound':
            if baseline is None or axis == 'baseline':
                raise ValueError('A response bound requires a preceding baseline')
            if not _hash(record.get('control_certificate_sha256')):
                raise ValueError('Missing owner response-bound certificate')
            bounds = record.get('line_bounds', {})
            if set(bounds) != targets:
                raise ValueError('A certified bound is required for every target line')
            axes.add(axis)
            for name, bound in bounds.items():
                _, strength, _ = baseline[name]
                for key, limit in (
                    ('frequency_cm', ACCEPTANCE_V1['frequency_cm']),
                    ('strength_D2', ACCEPTANCE_V1['absolute_strength_D2']+ACCEPTANCE_V1['relative_strength']*strength),
                    ('amplitude_D', ACCEPTANCE_V1['absolute_amplitude_D']+ACCEPTANCE_V1['relative_amplitude']*math.sqrt(strength)),
                ):
                    if _finite(bound.get(key), key) > limit:
                        failures.append(axis+':'+name+':'+key)
            continue
        if record.get('control_method', 'independent_refinement') != 'independent_refinement':
            raise ValueError('Unknown convergence control method')
        lines = record.get('lines', {})
        if set(lines) != targets:
            raise ValueError('Every target line must be qualified, including weak partners')
        parsed = {key: _line(line) for key, line in lines.items()}
        if axis == 'baseline':
            if baseline is not None:
                raise ValueError('Exactly one common reference is required')
            baseline = parsed
            continue
        if axis not in REQUIRED_CONTROLS:
            raise ValueError('Unknown independent convergence axis')
        if baseline is None:
            raise ValueError('Baseline must precede refinements')
        axes.add(axis)
        if not _hash(record.get('control_certificate_sha256')):
            raise ValueError('Missing source-bound independent refinement certificate')
        for name, (frequency, strength, amplitude) in parsed.items():
            ref_f, ref_s, ref_a = baseline[name]
            if len(amplitude) != len(ref_a):
                raise ValueError('Transition amplitude channels changed across a control')
            amplitude_error = math.sqrt(sum(abs(x-y)**2 for x, y in zip(amplitude, ref_a)))
            if (abs(frequency-ref_f) > ACCEPTANCE_V1['frequency_cm']
                    or abs(strength-ref_s) > ACCEPTANCE_V1['absolute_strength_D2']+ACCEPTANCE_V1['relative_strength']*max(strength, ref_s)
                    or amplitude_error > ACCEPTANCE_V1['absolute_amplitude_D']+ACCEPTANCE_V1['relative_amplitude']*max(math.sqrt(strength), math.sqrt(ref_s))):
                failures.append(axis+':'+name)
    failures += ['missing_control:'+axis for axis in REQUIRED_CONTROLS if axis not in axes]
    if baseline is None:
        failures.append('missing_baseline')
    return dict(schema='matrix.trinity.rovibrational_intensity_qualification.v1',
                protocol_id=INTENSITY_PROTOCOL, protocol_sha256=protocol.sha256,
                plan_sha256=plan['plan_sha256'], evidence_sha256=_digest(evidence),
                numerical_model_accepted=not failures,
                experimental_accuracy_certified=False,
                failures=sorted(set(failures)), electronic_jobs_launched=0)
