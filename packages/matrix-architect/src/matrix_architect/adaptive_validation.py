"""Versioned transfer of complete contact-field observation blocks.

This planner neither fits a field nor authorizes capture. Coverage constraints
and electronic-data identities are supplied by the acquisition protocol.
"""
import hashlib
import json

import numpy as np


def plan_validation_transfer(configuration_ids, errors, validation_ids, *,
                             strata, minimum_counts, maximum_transfers,
                             energy_tolerance=1.e-4, gradient_tolerance=1.e-4):
    """Transfer largest failing blocks without exhausting declared coverage.

    ``strata`` maps each validation identity to its coverage labels. Labels may
    represent channels, radial bins or orientation sectors. Every label that
    occurs must have an explicit minimum in ``minimum_counts``. Caller-provided
    labels must come from the geometric design, never the observed fit error.
    A blocked transfer leaves the failed geometry in validation and prevents
    the fit from being accepted.
    """
    ids = list(configuration_ids)
    controls = list(validation_ids)
    error = np.asarray(errors, float)
    if (not ids or any(not isinstance(v, str) or not v for v in ids)
            or len(set(ids)) != len(ids) or not controls
            or len(set(controls)) != len(controls) or not set(controls) <= set(ids)
            or error.ndim != 2 or error.shape[0] != len(ids) or error.shape[1] < 2
            or not np.all(np.isfinite(error)) or np.any(error < 0)):
        raise ValueError('unique observation identities and finite absolute E/G errors required')
    if (not isinstance(maximum_transfers, int) or isinstance(maximum_transfers, bool)
            or maximum_transfers < 0 or not np.isfinite(energy_tolerance)
            or not np.isfinite(gradient_tolerance)
            or energy_tolerance <= 0 or gradient_tolerance <= 0):
        raise ValueError('finite positive thresholds and a finite transfer budget required')
    if (set(strata) != set(controls) or '__total__' not in minimum_counts
            or any(not isinstance(n, int) or isinstance(n, bool) or n < 1
                   for n in minimum_counts.values())):
        raise ValueError('explicit positive minimum counts for the validation coverage required')
    labels = {}
    for name in controls:
        values = strata[name]
        if (not isinstance(values, (list, tuple)) or not values
                or any(not isinstance(v, str) or not v or v == '__total__' for v in values)
                or len(set(values)) != len(values)):
            raise ValueError('nonempty unique geometric coverage labels required')
        labels[name] = set(values) | {'__total__'}
    if set().union(*labels.values()) != set(minimum_counts):
        raise ValueError('every coverage label must have an explicit minimum')

    def counts(names):
        return {label: sum(label in labels[name] for name in names)
                for label in minimum_counts}

    initial = counts(controls)
    if any(initial[k] < n for k, n in minimum_counts.items()):
        raise ValueError('initial validation pool does not satisfy its declared coverage')
    score = np.maximum(error[:, 0]/energy_tolerance,
                       error[:, 1:].max(axis=1)/gradient_tolerance)
    lookup = dict(zip(ids, score.tolist()))
    ranking = sorted((v for v in controls if lookup[v] > 1),
                     key=lambda v: (-lookup[v], v))
    remaining = set(controls)
    promoted, coverage_blocked = [], []
    for name in ranking:
        if len(promoted) >= maximum_transfers:
            break
        candidate = counts(remaining - {name})
        if any(candidate[k] < n for k, n in minimum_counts.items()):
            coverage_blocked.append(name)
            continue
        remaining.remove(name)
        promoted.append(name)
    ordered_remaining = [v for v in controls if v in remaining]
    # A proposed transfer is not a passing fit: all moved blocks need a refit.
    training = [v for v in ids if v not in controls]
    return dict(schema='matrix.architect.validation_transfer_plan.v1',
                promoted_ids=promoted, remaining_validation_ids=ordered_remaining,
                failed_remaining_ids=[v for v in ranking if v in remaining],
                coverage_blocked_ids=coverage_blocked,
                initial_validation_count=len(controls),
                remaining_validation_count=len(remaining),
                coverage_before=initial, coverage_after=counts(remaining),
                minimum_counts=dict(minimum_counts),
                scores={v: lookup[v] for v in controls},
                energy_tolerance_hartree=energy_tolerance,
                gradient_tolerance_hartree_per_bohr=gradient_tolerance,
                training_pass=all(lookup[v] <= 1 for v in training),
                requires_refit=bool(promoted),
                observation_gates_pass=(not ranking and
                                        all(lookup[v] <= 1 for v in training)),
                capture_authorized=False)


def validation_transfer_receipt(plan, *, model_sha256, observations_sha256,
                                authorization, previous_receipt_sha256=None):
    """Bind a proposed role revision to unchanged scientific data and approval."""
    for digest in (model_sha256, observations_sha256):
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)):
            raise ValueError('model and immutable observation SHA256 identities required')
    if not isinstance(authorization, str) or not authorization.strip():
        raise ValueError('explicit authorization for the protocol/role revision required')
    if (plan.get('schema') != 'matrix.architect.validation_transfer_plan.v1'
            or plan.get('capture_authorized') is not False):
        raise ValueError('a validation plan cannot authorize capture')
    payload = dict(schema='matrix.architect.validation_transfer_receipt.v1',
                   model_sha256=model_sha256, observations_sha256=observations_sha256,
                   authorization=authorization,
                   previous_receipt_sha256=previous_receipt_sha256, plan=plan)
    raw = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return dict(payload, receipt_sha256=hashlib.sha256(raw.encode()).hexdigest())


def run_validation_transfer(request_path):
    """KEYMAKER planner with frozen model/data and explicit coverage/budget."""
    from pathlib import Path
    import socket
    source = Path(request_path).resolve()
    request = json.loads(source.read_text())
    if request.get('schema') != 'matrix.architect.adaptive_validation_request.v1':
        raise ValueError('unsupported adaptive validation request')
    if socket.getfqdn().lower() != request['compute_host'].lower():
        raise ValueError('declared numerical compute host required')
    def resolve(value):
        path = Path(value)
        return path if path.is_absolute() else source.parent/path
    for name in ('model', 'observations'):
        path = resolve(request[name])
        if hashlib.sha256(path.read_bytes()).hexdigest() != request['input_sha256'][name]:
            raise ValueError('adaptive validation input changed: '+name)
    with np.load(resolve(request['observations']), allow_pickle=False) as data:
        ids = data['ids'].astype(str).tolist()
        target, prediction = data['observations'], data['predictions']
        if target.shape != prediction.shape:
            raise ValueError('complete matching observation/prediction blocks required')
        plan = plan_validation_transfer(ids, abs(prediction-target),
            request['validation_ids'], strata=request['strata'],
            minimum_counts=request['minimum_counts'],
            maximum_transfers=request['maximum_transfers'])
    receipt = validation_transfer_receipt(plan,
        model_sha256=request['input_sha256']['model'],
        observations_sha256=request['input_sha256']['observations'],
        authorization=request['authorization'],
        previous_receipt_sha256=request.get('previous_receipt_sha256'))
    destination = resolve(request['output'])
    # Each role revision is a new artifact, never an overwrite of its source.
    with destination.open('x') as stream:
        stream.write(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
    return receipt
