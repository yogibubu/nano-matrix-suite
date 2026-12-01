"""Shared same-level rate qualification for the SCTST–SCT workflow.

These gates evaluate supplied calculations. They never fit a rate, replace a
missing calculation, or turn experimental agreement into component validation.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

SCHEMA = 'matrix.kinetics.molecular_qualification_request.v1'
IDENTITIES = ('potential', 'electronic_level', 'isotopes', 'coordinates',
              'stationary_field', 'statistics', 'rotations', 'transmission')
LIMITS = {'sam_selection': .02, 'scalar_reconstruction': .30}


def qualify_same_level_rates(request: dict) -> dict:
    if request.get('schema') != SCHEMA:
        raise ValueError('unsupported molecular qualification request')
    component = request.get('component')
    if component not in LIMITS:
        raise ValueError('declare sam_selection or scalar_reconstruction')
    if request.get('reference_kind') != 'same_level_complete':
        raise ValueError('component qualification requires a complete same-level calculation')
    left, right = request.get('candidate_identity', {}), request.get('reference_identity', {})
    for key in IDENTITIES:
        if not isinstance(left.get(key), str) or not left[key].strip() or left[key] != right.get(key):
            raise ValueError('missing or inconsistent same-level identity: '+key)
    t = np.asarray(request.get('temperatures_K'), float)
    rt = np.asarray(request.get('reference_temperatures_K'), float)
    candidate = np.asarray(request.get('candidate_rates'), float)
    reference = np.asarray(request.get('reference_rates'), float)
    if (t.ndim != 1 or t.size == 0 or not np.array_equal(t, rt)
            or candidate.shape != t.shape or reference.shape != t.shape
            or not np.all(np.isfinite([t, candidate, reference]))
            or np.any(t <= 0) or np.any(np.diff(t) <= 0)
            or np.any(candidate <= 0) or np.any(reference <= 0)):
        raise ValueError('identical ordered temperatures and positive finite rates required; no interpolation')
    if request.get('units') != 'cm3 molecule^-1 s^-1':
        raise ValueError('explicit molecular rate units required')
    controls = request.get('numerical_relative_changes')
    if not isinstance(controls, dict) or not controls:
        raise ValueError('independent numerical controls required')
    numerical = {}
    for name, value in controls.items():
        array = np.asarray(value, float)
        if array.shape != t.shape or not np.all(np.isfinite(array)):
            raise ValueError('each numerical control must cover every temperature')
        numerical[name] = float(np.max(np.abs(array)))
    with np.errstate(over='ignore',invalid='ignore'):
        errors = candidate/reference-1
    if not np.all(np.isfinite(errors)):
        raise ValueError('rate ratio exceeds finite numerical range')
    numerical_passed = all(value < .01 for value in numerical.values())
    rows_passed = np.abs(errors) <= LIMITS[component]
    passed = bool(numerical_passed and np.all(rows_passed))
    return dict(schema='matrix.kinetics.molecular_qualification_result.v1',
        component=component, qualified=passed, criterion_fraction=LIMITS[component],
        temperatures_K=t.tolist(), relative_errors=errors.tolist(),
        maximum_absolute_relative_error=float(np.max(np.abs(errors))),
        failed_temperatures_K=t[~rows_passed].tolist(),
        numerical_control_maxima=numerical, numerical_controls_passed=numerical_passed,
        reference_kind='same_level_complete', absolute_molecular_accuracy_assessed=False,
        general_transferability_established=False,
        request_sha256=hashlib.sha256(json.dumps(request,sort_keys=True,allow_nan=False).encode()).hexdigest())


def run_molecular_qualification(request):
    """KEYMAKER owner entry point, accepting a mapping or a saved JSON request."""
    if isinstance(request,(str,Path)):
        request=json.loads(Path(request).read_text())
    if request.get('schema')=='matrix.kinetics.spectral_qualification_request.v1':
        return qualify_spectral_rate_model(request)
    return qualify_same_level_rates(request)


def qualify_spectral_rate_model(request: dict) -> dict:
    """One molecule-independent gate for supplied fit, spectrum and rate evidence.

    Reuses the existing molecular qualification numerical budget (1% by
    default). Every stage is reported separately; numerical convergence never
    implies external molecular accuracy or completeness of an unsupplied bath.
    A failed/missing gate forbids promotion, without altering any input data.
    """
    if request.get('schema')!='matrix.kinetics.spectral_qualification_request.v1':
        raise ValueError('unsupported spectral rate qualification request')
    if not isinstance(request.get('physical_model'),str) or not request['physical_model'].strip() or not isinstance(request.get('units'),str) or not request['units'].strip():
        raise ValueError('explicit physical-model scope and rate units required')
    limits=request.get('thresholds',{})
    fit_limit=float(limits.get('fit_error_cm',10.))
    overlap_limit=float(limits.get('minimum_state_overlap',.9))
    numerical_limit=float(limits.get('relative_rate_change',.01))
    if (not np.isfinite(fit_limit) or fit_limit<=0 or not 0<overlap_limit<=1
            or not np.isfinite(numerical_limit) or numerical_limit<=0):
        raise ValueError('positive finite fit/rate tolerances and an overlap probability required')
    t=np.asarray(request.get('temperatures_K'),float)
    rate=np.asarray(request.get('rates'),float)
    if (t.ndim!=1 or not len(t) or np.any(t<=0) or np.any(np.diff(t)<=0)
            or rate.shape[-1:]!=t.shape or not np.all(np.isfinite(t))
            or not np.all(np.isfinite(rate)) or np.any(rate<=0)):
        raise ValueError('positive finite rates at ordered temperatures required')
    evidence=request.get('evidence',{})
    def scalar(name):
        v=evidence.get(name)
        if v is None:return None
        v=float(v)
        if not np.isfinite(v):raise ValueError('nonfinite qualification evidence: '+name)
        return v
    error=scalar('maximum_reserved_fit_error_cm');metric=scalar('minimum_metric_eigenvalue_cm')
    overlap=scalar('minimum_selected_state_overlap');bound=scalar('minimum_full_energy_linear_bound_cm')
    gates=dict(fit=error is not None and 0<=error<=fit_limit,
               potential_domain=evidence.get('fitted_domain_lower_well_free') is True,
               metric=metric is not None and metric>0,
               state_assignment=overlap is not None and overlap_limit<=overlap<=1,
               full_energy_bound=bound is not None and bound>=-1e-8)
    controls=request.get('rate_controls',{});maxima={}
    if not isinstance(controls,dict):raise ValueError('named rate controls required')
    for name in dict.fromkeys(('table','basis','state_transport',*controls)):
        candidate=controls.get(name)
        if candidate is None:gates[name]=False;continue
        reference=rate
        if isinstance(candidate,dict):
            reference=np.asarray(candidate.get('reference_rates'),float)
            candidate=candidate.get('candidate_rates')
        candidate=np.asarray(candidate,float)
        if (candidate.shape!=rate.shape or reference.shape!=rate.shape
                or not np.all(np.isfinite(candidate)) or not np.all(np.isfinite(reference))
                or np.any(candidate<=0) or np.any(reference<=0)):
            raise ValueError('each rate control must match every supplied rate')
        maxima[name]=float(np.max(abs(candidate/reference-1)))
        gates[name]=maxima[name]<=numerical_limit
    identities=request.get('source_sha256',{})
    gates['provenance']=bool(identities) and all(isinstance(v,str) and len(v)==64 and all(c in '0123456789abcdef'for c in v)for v in identities.values())
    return dict(schema='matrix.kinetics.spectral_qualification_result.v1',qualified=bool(all(gates.values())),
        gates=gates,rate_control_maxima=maxima,thresholds=dict(fit_error_cm=fit_limit,
        minimum_state_overlap=overlap_limit,relative_rate_change=numerical_limit),
        temperatures_K=t.tolist(),physical_model=request.get('physical_model'),
        absolute_molecular_accuracy_assessed=False,full_molecular_spectrum_validated=False,
        request_sha256=hashlib.sha256(json.dumps(request,sort_keys=True,allow_nan=False).encode()).hexdigest())
