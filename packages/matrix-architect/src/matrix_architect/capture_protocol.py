"""Finite saved-data capture fits with independent control and tail acceptance.

ORACLE/SMITH provide geometry and observation jets; existing ZAFF evaluators
provide the common field. This owner fits only the remaining energy/derivative
rows. It has no electronic backend and cannot acquire or relabel observations.
"""
import hashlib
import json
import socket
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .partitioned_residual import ResidualJets, PartitionedResidualFit

PROTOCOL_ID = 'zaff-attachment-domain-fit.v1'


def select_saved_capture_residual(jets, observations, common, excluded_indices, *,
        length_groups, initial_candidates, log_bounds, maximum_iterations=100,
        energy_tolerance=1.e-4, derivative_tolerance=1.e-4, observation_weights=None,
        require_training_accuracy=False, optimize_starts=1):
    """Select residual metric/regularization using retained configurations only.

    The common field is already frozen. Configuration exclusion therefore
    validates the added residual conditionally on that common field, rather
    than repeating its original estimation. Excluded values never select a
    metric, regularization, model size, or acceptance tolerance.
    When requested, known training energy and derivative tolerances are hard
    constraints on metric selection, independently of excluded observations.
    """
    y, mean = np.asarray(observations, float), np.asarray(common, float)
    held, groups = np.asarray(excluded_indices), np.asarray(length_groups)
    candidates, bounds = np.asarray(initial_candidates, float), np.asarray(log_bounds, float)
    if (y.shape != (len(jets.descriptors), jets.derivatives.shape[1]+1)
            or mean.shape != y.shape or not np.all(np.isfinite(y))
            or not np.all(np.isfinite(mean)) or held.ndim != 1
            or held.dtype.kind not in 'iu' or not len(held)
            or len(set(held)) != len(held) or np.any(held < 0) or np.any(held >= len(y))
            or groups.shape not in ((jets.descriptors.shape[1],),
                (jets.amplitudes.shape[1],jets.descriptors.shape[1])) or groups.dtype.kind not in 'iu'
            or np.any(groups < 0) or set(groups.ravel()) != set(range(int(groups.max())+1))
            or candidates.ndim != 2 or candidates.shape[1] != int(groups.max())+2
            or not len(candidates) or not np.all(np.isfinite(candidates)) or np.any(candidates <= 0)
            or bounds.shape != (candidates.shape[1], 2) or not np.all(np.isfinite(bounds))
            or np.any(bounds[:, 0] >= bounds[:, 1])
            or not isinstance(optimize_starts, int) or optimize_starts < 1
            or not isinstance(maximum_iterations, int) or maximum_iterations < 1
            or not np.isfinite(energy_tolerance) or energy_tolerance <= 0
            or not np.isfinite(derivative_tolerance) or derivative_tolerance <= 0):
        raise ValueError('finite retained/control jets and explicit bounded metric search required')
    train = np.setdiff1d(np.arange(len(y)), held)
    if len(train) < 2:
        raise ValueError('at least two retained configurations required')
    residual = y-mean
    weights = np.ones(len(y)) if observation_weights is None else np.asarray(observation_weights,float)
    if (weights.shape != (len(y),) or not np.all(np.isfinite(weights))
            or np.any(weights <= 0)):
        raise ValueError('positive finite per-configuration selection weights required')
    scale = np.r_[energy_tolerance, np.full(y.shape[1]-1, derivative_tolerance)]
    best = None
    calls = 0
    rejected_training = 0

    def objective(log_parameters):
        nonlocal best, calls, rejected_training
        parameters = np.exp(log_parameters)
        try:
            model = PartitionedResidualFit(jets.subset(train), residual[train],
                length=parameters[:-1][groups], noise=parameters[-1])
            # K alpha = y - noise**2 alpha: the in-sample discrepancy is
            # available exactly from the solved system, without another kernel.
            training_error = model.noise**2*model.coefficients.reshape(model.observations.shape)
            if require_training_accuracy and np.max(abs(training_error)/scale) > 1.:
                rejected_training += 1
                return 1.e12+float(np.mean((training_error/scale)**2))
            loo = model.leave_configuration_out()-residual[train]
            score = float(np.sum(weights[train,None]*(loo/scale)**2)
                /(weights[train].sum()*loo.shape[1]))
        except np.linalg.LinAlgError:
            return 1.e12
        calls += 1
        if best is None or score < best[0]:
            best = (score, np.array(log_parameters, copy=True), model, loo)
        return score

    starts = []
    for candidate in candidates:
        log = np.log(candidate)
        if np.any(log < bounds[:, 0]) or np.any(log > bounds[:, 1]):
            raise ValueError('initial metric lies outside declared bounds')
        starts.append((objective(log), log))
    if best is None:
        raise ValueError('no admissible residual metric; supply training-accurate initial candidates'
            if require_training_accuracy else 'no numerically admissible residual metric')
    selected_starts = sorted(starts, key=lambda item:item[0])[:optimize_starts]
    for _, initial in selected_starts:
        minimize(objective, initial, method='Nelder-Mead', bounds=bounds,
            options={'maxiter':maximum_iterations, 'xatol':.02, 'fatol':1.e-5})
    score, parameters, model, loo = best
    prediction = mean+model.predict(jets)
    error = prediction-y
    def stats(indices):
        return dict(energy_max_hartree=float(np.max(abs(error[indices, 0]))),
                    derivative_max=float(np.max(abs(error[indices, 1:]))))
    training, validation = stats(train), stats(held)
    passed = all(row['energy_max_hartree'] <= energy_tolerance
                 and row['derivative_max'] <= derivative_tolerance
                 for row in (training, validation))
    return model, dict(protocol_id=PROTOCOL_ID, training=training, validation=validation,
        excluded_indices=held.tolist(), excluded_targets_used_for_selection=False,
        common_field_refitted=False, conditional_configuration_exclusion_objective=score,
        fixed_observation_weights=observation_weights is not None,
        training_accuracy_required=bool(require_training_accuracy),
        optimization_starts=len(selected_starts),
        training_inaccurate_candidates_rejected=rejected_training,
        parameters=np.exp(parameters).tolist(), metric_evaluations=calls,
        sample_accuracy_pass=passed, physical_field_qualified=False,
        energy_tolerance_hartree=energy_tolerance, derivative_tolerance=derivative_tolerance), prediction


def run_saved_capture_fit(request_path, output_path):
    """KEYMAKER saved-jet entry point; new evidence versions never overwrite old ones."""
    request_path, output_path = Path(request_path), Path(output_path)
    request = json.loads(request_path.read_text())
    if request.get('schema') != 'matrix.architect.saved_capture_fit_request.v1':
        raise ValueError('unsupported capture fitting request')
    if socket.getfqdn().lower() != request['compute_host'].lower():
        raise ValueError('numerical execution host differs from the declared host')
    if output_path.exists():
        raise FileExistsError('write a new result version')
    if request['source_provenance'].get('leading_c6_short_range_angular_multiplier') is not False:
        raise ValueError('the declared native C6 tail must exclude unconstrained short-range angular multipliers')
    source = Path(request['observation_jets'])
    if hashlib.sha256(source.read_bytes()).hexdigest() != request['observation_jets_sha256']:
        raise ValueError('observation or common-field jets changed')
    with np.load(source, allow_pickle=False) as data:
        jets = ResidualJets(*[data[k] for k in ('descriptors', 'derivatives',
            'amplitudes', 'amplitude_derivatives')])
        model, report, prediction = select_saved_capture_residual(jets,
            data['observations'], data['common'], data['excluded_indices'], **request['selection'])
    tail = request['tail']
    bound = model.descriptor_slice_bound(tail['fixed_indices'], tail['fixed_values'],
                                        amplitude_l1_bound=tail['amplitude_l1_bound'])
    lower = float(tail['native_attractive_coefficient'])-bound
    report.update(tail_residual_coefficient_bound=bound, attractive_tail_lower_bound=lower,
        attractive_tail_certified=bool(lower > 0), new_electronic_jobs=0,
        observation_jets_sha256=request['observation_jets_sha256'],
        request_sha256=hashlib.sha256(request_path.read_bytes()).hexdigest(),
        source_provenance=request['source_provenance'])
    output_path.mkdir(parents=True)
    (output_path/'model.json').write_text(json.dumps(model.to_dict(), indent=2)+'\n')
    (output_path/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    np.savez(output_path/'prediction.npz', prediction=prediction)
    return report


def qualify_saved_capture_fit(request_path, output_path):
    """Accept a saved fit only with matching model and numerical field evidence."""
    request = json.loads(Path(request_path).read_text())
    output_path = Path(output_path)
    if request.get('schema') != 'matrix.architect.saved_capture_qualification_request.v1':
        raise ValueError('unsupported capture qualification request')
    if output_path.exists():
        raise FileExistsError('write a new qualification version')
    def read_evidence(key):
        item = request[key]
        path = Path(item['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('changed capture evidence: '+key)
        return path
    fit_folder = Path(request['fit_directory'])
    report = json.loads((fit_folder/'report.json').read_text())
    model = json.loads((fit_folder/'model.json').read_text())
    model_id = hashlib.sha256(json.dumps(model, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    shape = json.loads(read_evidence('field_checks').read_text())
    if shape.get('model_semantic_sha256') != model_id:
        raise ValueError('shape evidence refers to a different fitted model')
    data_path = read_evidence('observation_jets')
    if request['observation_jets']['sha256'] != report['observation_jets_sha256']:
        raise ValueError('shape qualification uses different observations')
    with np.load(data_path, allow_pickle=False) as rows:
        retained = np.setdiff1d(np.arange(len(rows['observations'])), rows['excluded_indices'])
        minimum = float(np.min(rows['observations'][retained, 0]))
    with np.load(read_evidence('field_evaluations'), allow_pickle=False) as numerical:
        values = numerical['prediction']
        fitted = np.load(fit_folder/'prediction.npz')['prediction']
        parity = float(np.max(abs(values[:len(fitted)]-fitted)))
        all_finite = bool(np.all(np.isfinite(values)))
        sampled_minimum = float(np.min(values[:, 0]))
    errors = [abs(v['analytic']-v['numeric']) for v in shape['finite_difference_cases']]
    rigid_energy = [v['energy_error'] for v in shape['rigid_cases']]
    rigid_gradient = [v['gradient_error'] for v in shape['rigid_cases']]
    reference = [v['reference_monotone_positive'] for v in shape['radial_cuts']
                 if v.get('reference_monotone_positive') is not None]
    passed = bool(report['sample_accuracy_pass'] and report['attractive_tail_certified']
        and all_finite and parity <= 1.e-10 and errors and np.all(np.isfinite(errors))
        and max(errors) <= 1.e-6 and rigid_energy and rigid_gradient
        and max(rigid_energy) <= 1.e-10 and max(rigid_gradient) <= 1.e-10
        and reference and all(reference)
        and sampled_minimum >= minimum-report['energy_tolerance_hartree'])
    result = dict(schema='matrix.architect.saved_capture_qualification.v1',
        protocol_id='zaff-attachment-domain-check.v1', physical_field_qualified=passed,
        model_semantic_sha256=model_id, fitted_prediction_parity_max=parity,
        finite_difference_max_error=float(max(errors)) if errors else None,
        numerical_geometries=shape['numerical_geometries'],
        sampled_minimum_energy_hartree=sampled_minimum,
        minimum_retained_energy_hartree=minimum,
        qualification_scope='declared observations, global attractive-tail bound, conservative rigid forces, rigid invariance and sampled radial paths',
        new_electronic_jobs=0, evidence=request)
    output_path.write_text(json.dumps(result, indent=2)+'\n')
    return result


def load_qualified_capture_field(model_path, qualification_path):
    """Load the complete scalar field only with matching numerical evidence.

    Both parameter bytes and the scientific evaluator identity are checked.
    The electronic fit, its shape prior and statistical flux convergence are
    separate contracts; this loader does not certify a quadrature or a rate.
    """
    from .capture_batch import FrozenCaptureInteraction
    model_path,qualification_path=Path(model_path),Path(qualification_path)
    q=json.loads(qualification_path.read_text())
    required={'retained_neighborhood_minima','reference_parent_identity',
        'regression_tests','adversarial_minima','full_surface_support','observations',
        'independent_cartesian_component_check','force_refinement',
        'rigid_energy_invariance','positive_subleading_completion',
        'global_shape_samples','shape_identity'}
    if (q.get('schema')!='matrix.architect.global_inner_capture_qualification.v1'
            or q.get('physical_field_qualified')is not True
            or not required.issubset(q.get('conditions',{}))
            or not all(q['conditions'][k]is True for k in required)
            or q.get('evidence_sha256',{}).get('model')!=hashlib.sha256(model_path.read_bytes()).hexdigest()):
        raise ValueError('complete field qualification and unchanged parameter bytes required')
    for name in ('training_energy_max','training_derivative_max',
                 'excluded_energy_max','excluded_derivative_max',
                 'excluded_rigid_cartesian_component_max'):
        value=q['statistics'][name]
        if not np.isfinite(value)or value<0 or value>1e-4:
            raise ValueError('qualified capture observation tolerances were not met')
    record=json.loads(model_path.read_text())
    if record.get('schema') == 'matrix.architect.frozen_pose_capture.v1':
        from .capture_pose import FrozenPoseCaptureInteraction
        field = FrozenPoseCaptureInteraction(record)
    elif record.get('schema') == 'matrix.architect.component_capture.v1':
        from .component_capture import ComponentCaptureInteraction
        field = ComponentCaptureInteraction(record)
    elif record.get('schema') == 'matrix.architect.scan_completed_capture.v1':
        from .scan_completed_capture import ScanCompletedCaptureInteraction
        field = ScanCompletedCaptureInteraction(record)
    else:
        field = FrozenCaptureInteraction(record)
    if (q.get('potential_id')!=field.potential_id
            or q.get('implementation_id')!=field.implementation_id):
        raise ValueError('capture field or implementation changed after qualification')
    return field,q
