"""Production cannot reuse a passing subset after new controls fail."""
from copy import deepcopy
import hashlib
from importlib import resources

import pytest

from matrix_architect.capture_generation import (
    verify_capture_electronic_domain, verify_capture_validation_set,
)


def validation_set():
    controls = [f'control-{i}' for i in range(50)]
    return dict(schema='matrix.architect.capture_validation_set.v1', model_sha256='model',
        excluded_targets_used_for_fit=False, electronic_references_qualified=True,
        retained_ids=['fit-a', 'fit-b'], fit_configuration_ids=['fit-a', 'fit-b'],
        validation_ids=controls, control_catalog_ids=controls.copy(),
        energy_unit='hartree', gradient_unit='hartree/bohr',
        observations=[[0., 0., 0.] for _ in range(52)],
        predictions=[[1.e-5, -2.e-5, 3.e-5] for _ in range(52)])


def test_recomputes_both_tolerances_over_every_control():
    evidence = validation_set()
    result = verify_capture_validation_set(evidence, model_sha256='model')
    assert result['validation']['count'] == 50
    assert result['validation']['projected_gradient_max_hartree_per_bohr'] == 3.e-5
    evidence['predictions'][-1][2] = 1.01e-4
    with pytest.raises(ValueError, match='thresholds'):
        verify_capture_validation_set(evidence, model_sha256='model')


@pytest.mark.parametrize('change', ['omit', 'leak', 'stale', 'nonfinite', 'units'])
def test_rejects_incomplete_or_changed_evidence(change):
    evidence = deepcopy(validation_set())
    if change == 'omit':
        evidence['validation_ids'].pop()
        evidence['observations'].pop()
        evidence['predictions'].pop()
    elif change == 'leak':
        evidence['fit_configuration_ids'].append('control-49')
    elif change == 'stale':
        evidence['model_sha256'] = 'another-model'
    elif change == 'nonfinite':
        evidence['predictions'][-1][0] = float('nan')
    else:
        evidence['gradient_unit'] = 'hartree/angstrom'
    with pytest.raises(ValueError):
        verify_capture_validation_set(evidence, model_sha256='model')


def test_passing_radial_controls_do_not_hide_an_angular_failure():
    complete = validation_set()
    complete['predictions'][-1][1] = .003
    coverage = dict(schema='matrix.architect.capture_electronic_coverage.v2',
        model_sha256='model', qualification_sha256='qualification', coordinate_id='coordinates',
        validation_set=complete, channels={'contact': [dict(
            control_id=f'control-{i}', radius_angstrom=radius, excluded_from_fit=True,
            electronic_reference_qualified=True, energy_error_hartree=1.e-5,
            maximum_projected_gradient_error_hartree_per_bohr=1.e-5)
            for i, radius in enumerate((2., 6.))]})
    with pytest.raises(ValueError, match='thresholds'):
        verify_capture_electronic_domain(coverage, model_sha256='model',
            qualification_sha256='qualification', coordinate_id='coordinates',
            required_radii={'contact': [2.5, 5.]})


def test_active_protocol_keeps_the_previous_description_unchanged():
    from matrix_core import resolve_keymaker_protocol
    active = resolve_keymaker_protocol('bane_qualified_capture')
    assert active.protocol_id == 'bane-qualified-capture.v2'
    archived = resources.files('matrix_core').joinpath(
        'data/keymaker_protocol_archive/bane-qualified-capture.v1.json').read_bytes()
    assert hashlib.sha256(archived).hexdigest() == (
        '69b5893a89aed23122f26575789df46735efdedbe269adcceb88e16ec29f5a52')
