"""Qualification gates for using a ZAFF capture field in its electronic domain."""
from pathlib import Path
import json
import math
import numpy as np

from matrix_core import sha256_file


def verify_capture_validation_set(evidence, *, model_sha256):
    """Check the complete frozen E/G set, not a passing regional subset.

    Configuration identities apply to every energy and directional derivative
    row. The catalog contains all controls retained across fit refinements.
    Predictions belong to the exact scalar model being authorized. This is an
    accuracy gate; it does not certify surface-family convergence.
    """
    if (not isinstance(evidence, dict)
            or evidence.get('schema') != 'matrix.architect.capture_validation_set.v1'
            or evidence.get('model_sha256') != model_sha256
            or evidence.get('excluded_targets_used_for_fit') is not False):
        raise ValueError('complete frozen capture validation set required')
    retained = evidence.get('retained_ids', [])
    controls = evidence.get('validation_ids', [])
    catalog = evidence.get('control_catalog_ids', [])
    fitted = evidence.get('fit_configuration_ids', [])
    if (any(not isinstance(v, list) for v in (retained, controls, catalog, fitted))
            or not retained or not controls
            or any(not isinstance(v, str) or not v for v in retained+controls+catalog+fitted)
            or len(set(retained+controls)) != len(retained)+len(controls)
            or len(set(catalog)) != len(catalog) or set(catalog) != set(controls)
            or len(set(fitted)) != len(fitted) or set(fitted) != set(retained)):
        raise ValueError('preserve every control and exclude its complete E/G block from fitting')
    target = np.asarray(evidence.get('observations'), float)
    predicted = np.asarray(evidence.get('predictions'), float)
    if (target.ndim != 2 or target.shape[0] != len(retained)+len(controls)
            or target.shape[1] < 2 or predicted.shape != target.shape
            or not np.all(np.isfinite(target)) or not np.all(np.isfinite(predicted))
            or evidence.get('electronic_references_qualified') is not True
            or evidence.get('energy_unit') != 'hartree'
            or evidence.get('gradient_unit') != 'hartree/bohr'):
        raise ValueError('qualified finite energy/projected-gradient blocks in atomic units required')
    error = abs(predicted-target)
    result = {}
    for name, rows in (('retained', error[:len(retained)]),
                       ('validation', error[len(retained):])):
        result[name] = dict(count=len(rows), energy_max_hartree=float(rows[:, 0].max()),
                           projected_gradient_max_hartree_per_bohr=float(rows[:, 1:].max()))
    if np.any(error > 1.e-4):
        raise ValueError('complete capture E/G set fails the 1e-4 atomic-unit thresholds')
    return result


def verify_capture_electronic_domain(evidence, *, model_sha256, qualification_sha256,
                                     coordinate_id, required_radii):
    """Require independent E/G evidence covering each requested channel and radius."""
    if (not isinstance(evidence, dict)
            or evidence.get('schema') != 'matrix.architect.capture_electronic_coverage.v2'
            or evidence.get('model_sha256') != model_sha256
            or evidence.get('qualification_sha256') != qualification_sha256
            or evidence.get('coordinate_id') != coordinate_id):
        raise ValueError('ZAFF electronic coverage must bind this field, qualification and coordinates')
    verify_capture_validation_set(evidence.get('validation_set'), model_sha256=model_sha256)
    all_controls = set(evidence['validation_set']['validation_ids'])
    regions = evidence.get('channels')
    if not isinstance(regions, dict) or not required_radii:
        raise ValueError('ZAFF electronic coverage must declare the requested channels')
    for channel, radii in required_radii.items():
        rows = regions.get(channel, ())
        names = set()
        covered = []
        for row in rows:
            name = row['control_id']
            radius = float(row['radius_angstrom'])
            errors = (float(row['energy_error_hartree']),
                      float(row['maximum_projected_gradient_error_hartree_per_bohr']))
            if (name not in all_controls or name in names or row.get('excluded_from_fit') is not True
                    or row.get('electronic_reference_qualified') is not True
                    or not math.isfinite(radius) or radius <= 0
                    or any(not math.isfinite(value) or abs(value) > 1e-4 for value in errors)
                    or errors[1] < 0):
                raise ValueError(f'ZAFF electronic controls failed for channel {channel}')
            names.add(name)
            covered.append(radius)
        if (len(covered) < 2 or not radii
                or any(not math.isfinite(r) or r < min(covered)-1e-9 or r > max(covered)+1e-9
                       for r in radii)):
            raise ValueError(f'ZAFF electronic controls do not cover the requested radii for {channel}')


def load_qualified_zaff_selection(request, directory):
    """Load a qualified scalar evaluator before generating a point list."""
    source = request.get('zaff_source')
    if not isinstance(source, dict):
        raise ValueError('ZAFF-guided point selection requires a qualified field and electronic coverage')
    from .capture_protocol import load_qualified_capture_field

    files = {}
    for key in ('model', 'qualification', 'electronic_coverage'):
        path = Path(directory) / source[key]['path']
        digest = sha256_file(path)
        if digest != source[key]['sha256']:
            raise ValueError(f'ZAFF selection input changed: {key}')
        files[key] = path
    field, _ = load_qualified_capture_field(files['model'], files['qualification'])
    if (request.get('field_sha256', source['model']['sha256']) != source['model']['sha256']
            or request.get('potential_id', field.potential_id) != field.potential_id):
        raise ValueError('ZAFF point selection used a different field')
    evidence = json.loads(files['electronic_coverage'].read_text())
    verify_capture_electronic_domain(evidence.get('electronic_coverage', evidence),
        model_sha256=source['model']['sha256'], qualification_sha256=source['qualification']['sha256'],
        coordinate_id=request['coordinate_id'], required_radii=source['requested_radii_angstrom'])
    return field


def require_qualified_zaff_selection(request, directory):
    """Recheck the field and the declared domain before executing selected jobs."""
    if not {'field_sha256', 'potential_id', 'zaff_source'}.intersection(request):
        return
    load_qualified_zaff_selection(request, directory)
    source = request['zaff_source']
    if set(source['selections']) != {job['id'] for job in request['jobs']}:
        raise ValueError('ZAFF selection proof must cover the frozen point list')
    for selection in source['selections'].values():
        radii = source['requested_radii_angstrom'].get(selection['channel'], ())
        if selection['radius_angstrom'] not in radii:
            raise ValueError('selected point is outside the declared ZAFF search domain')
