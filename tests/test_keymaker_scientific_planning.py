"""Functional qualification of read-only KEYMAKER scientific proposals."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

from jsonschema import Draft202012Validator
import pytest

import matrix_core
from matrix_core.protocol_library import load_keymaker_protocol_library
from matrix_core.scientific_planning import (
    SCIENTIFIC_REQUEST_SCHEMA, build_scientific_plan, main,
)


LIBRARY = load_keymaker_protocol_library()
LOCK = 'lock-rovibrational-workflow.v1'
CHAIN = 'link-sycart-hessian.v1'


def request(**overrides):
    return dict(schema=SCIENTIFIC_REQUEST_SCHEMA, objective='Calcolare lo spettro rovibrazionale con LOCK',
                protocol_id=LOCK, **overrides)


def calibration(count=10, seconds=2.):
    return dict(work_units=count, unit='synthetic workflow unit', seconds_per_unit=seconds,
                calibration_reference='synthetic-test:calibration-1')


def artifact(name='surface', schema='matrix.lock.lam_rotation_surface.v1', **extras):
    return dict(name=name, schema=schema, reference='/not-opened/fixture.npz', **extras)


@pytest.mark.parametrize('identifier', [m.protocol_id for m in LIBRARY.list_protocols(status='approved')])
def test_every_approved_protocol_uses_exact_library_contract(identifier):
    payload = request()
    payload['protocol_id'] = identifier
    plan = build_scientific_plan(payload)
    chain = LIBRARY.dependency_order(identifier)
    assert plan['selected_protocol_id'] == identifier
    assert plan['library_sha256'] == LIBRARY.sha256
    assert [s['protocol_id'] for s in plan['steps']] == [m.protocol_id for m in chain]
    assert plan['execution_authorized'] is False
    assert plan['physical_accuracy_certified'] is False
    assert plan['cost']['total_serial_seconds'] is None
    for step, manifest in zip(plan['steps'], chain, strict=True):
        assert step['protocol_sha256'] == manifest.sha256
        assert (step['owner_api'], step['action']) == (manifest.owner_api, manifest.action)
        assert step['coordinate_policy'] == manifest.coordinate_policy
        assert step['backend_policy'] == manifest.backend_policy
        assert step['routes'] == [dict(menu=r.menu, action=r.action, options=dict(r.option_equals)) for r in manifest.routes]
    assert [c['requirement'] for c in plan['acceptance_criteria']] == [g for m in chain for g in m.gates]
    assert all(c['status'] == 'not_evaluated' for c in plan['acceptance_criteria'])


def test_missing_artifacts_declared_data_and_no_implicit_conversion():
    plan = build_scientific_plan(request())
    assert plan['status'] == 'needs_inputs'
    assert [(a['name'], a['schema']) for a in plan['missing_data']] == [('surface', 'matrix.lock.lam_rotation_surface.v1')]
    wrong = build_scientific_plan(request(available_artifacts=[artifact(schema='matrix.core.molecular_surface.v1')]))
    assert wrong['status'] == 'needs_inputs'
    declared = build_scientific_plan(request(available_artifacts=[artifact(protocol_id=LOCK)]))
    assert declared['status'] == 'proposed_for_review'
    assert declared['missing_data'] == []
    assert declared['steps'][0]['inputs'][0]['status'] == 'declared_unvalidated'
    assert declared['execution_authorized'] is False


def test_dependency_outputs_only_propose_semantic_bindings():
    payload = request()
    payload['protocol_id'] = CHAIN
    plan = build_scientific_plan(payload)
    assert [s['protocol_id'] for s in plan['steps']] == ['sonic-soop-default.v1', CHAIN]
    sonic = next(a for a in plan['missing_data'] if a['protocol_id'] == CHAIN and a['name'] == 'sonic_definition')
    assert sonic['status'] == 'missing'
    assert sonic['upstream_candidates'] == [dict(protocol_id='sonic-soop-default.v1', name='sonic_definition',
                                                schema='matrix.smith.definition.v1', status='planned_not_produced')]


@pytest.mark.parametrize('objective,selected', [
    ('Native harmonic FC HT vibronic spectroscopy', None),
    ('spettro rotazionale', None), ('rotazionale', None), ('zzzzzzzz', None),
])
def test_objective_retrieval_and_ambiguity(objective, selected):
    plan = build_scientific_plan(dict(schema=SCIENTIFIC_REQUEST_SCHEMA, objective=objective))
    assert plan['selected_protocol_id'] == selected
    assert plan['execution_authorized'] is False
    if selected is None:
        assert plan['status'] == 'needs_clarification'
        assert plan['steps'] == []
    if objective == 'spettro rotazionale':
        assert 'rotational' in plan['candidates'][0]['matched_terms']
    if objective == 'Native harmonic FC HT vibronic spectroscopy':
        # The unified catalog has several applicable vibronic protocols;
        # ambiguity must stay explicit rather than selecting one silently.
        assert 'sati-harmonic-vibronic.v1' in {row['protocol_id'] for row in plan['candidates']}
        exact = build_scientific_plan(dict(schema=SCIENTIFIC_REQUEST_SCHEMA,
            objective=objective, protocol_id='sati-harmonic-vibronic.v1'))
        assert exact['selected_protocol_id'] == 'sati-harmonic-vibronic.v1'
        assert exact['execution_authorized'] is False


def test_alias_and_nonapproved_protocol_rejection():
    payload = request()
    payload['protocol_id'] = 'sycart_hessian'
    assert build_scientific_plan(payload)['selected_protocol_id'] == CHAIN
    root = LIBRARY.resolve(LOCK)
    unapproved = replace(LIBRARY, manifests=(replace(root, status='draft'),))
    with pytest.raises(ValueError, match='approved'):
        build_scientific_plan(request(), library=unapproved)
    dependency = LIBRARY.resolve('sonic-soop-default.v1')
    bad_chain = replace(LIBRARY, manifests=(replace(dependency, status='deprecated'), LIBRARY.resolve(CHAIN)))
    payload['protocol_id'] = CHAIN
    with pytest.raises(ValueError, match='dependency is not approved'):
        build_scientific_plan(payload, library=bad_chain)


@pytest.mark.parametrize('budget,expected', [(19., 'exceeded'), (20., 'within_estimate'), (21., 'within_estimate')])
def test_calibrated_cost_and_budget_boundary(budget, expected):
    plan = build_scientific_plan(request(cost_estimates={LOCK: calibration()}, maximum_serial_seconds=budget))
    assert plan['cost']['total_serial_seconds'] == 20.
    assert plan['cost']['budget_status'] == expected
    assert plan['cost']['memory_bytes'] is None
    assert plan['cost']['wall_seconds'] is None
    assert plan['steps'][0]['cost']['calibration_reference'] == 'synthetic-test:calibration-1'
    assert plan['status'] == ('over_budget' if expected == 'exceeded' else 'needs_inputs')


@pytest.mark.parametrize('budget,expected', [(19., 'exceeded'), (21., 'unknown')])
def test_partial_cost_never_claims_budget_feasibility(budget, expected):
    payload = request(cost_estimates={CHAIN: calibration()}, maximum_serial_seconds=budget)
    payload['protocol_id'] = CHAIN
    plan = build_scientific_plan(payload)
    assert plan['cost']['status'] == 'partial'
    assert plan['cost']['known_serial_seconds'] == 20.
    assert plan['cost']['total_serial_seconds'] is None
    assert plan['cost']['unknown_protocols'] == ['sonic-soop-default.v1']
    assert plan['cost']['budget_status'] == expected


def test_complete_dependency_cost_sums_each_step_once():
    payload = request(cost_estimates={CHAIN: calibration(), 'sonic-soop-default.v1': calibration(3, 5.)})
    payload['protocol_id'] = CHAIN
    plan = build_scientific_plan(payload)
    assert plan['cost']['total_serial_seconds'] == 35.
    assert plan['cost']['unknown_protocols'] == []


def test_acceptance_targets_preserve_exact_gates_and_remain_unevaluated():
    target = dict(protocol_id=LOCK, gate=LIBRARY.resolve(LOCK).gates[0], metric='fixture_residual',
                  operator='<=', threshold=1e-8, unit='MHz')
    plan = build_scientific_plan(request(acceptance_targets=[target]))
    assert plan['acceptance_criteria'][0]['numerical_targets'] == [target]
    assert plan['acceptance_criteria'][0]['evidence_required'] is True
    assert all(c['status'] == 'not_evaluated' for c in plan['acceptance_criteria'])
    assert plan['acceptance_criteria'][1]['numerical_targets'] == []


def test_deterministic_digest_and_no_request_mutation():
    payload = request(cost_estimates={LOCK: calibration()}, available_artifacts=[artifact()])
    original = deepcopy(payload)
    first = build_scientific_plan(payload)
    assert payload == original
    assert first == build_scientific_plan(payload)
    digest = first.pop('plan_sha256')
    assert digest == hashlib.sha256(json.dumps(first, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    first['request']['cost_estimates'][LOCK]['work_units'] = 999
    assert payload == original


@pytest.mark.parametrize('update', [
    {'schema': 'wrong'}, {'objective': ''}, {'objective': True}, {'unexpected': 1},
    {'protocol_id': ''}, {'protocol_id': 'unknown-protocol.v1'},
    {'available_artifacts': {}}, {'available_artifacts': [artifact(), artifact()]},
    {'available_artifacts': [artifact(), artifact(protocol_id=LOCK)]},
    {'available_artifacts': [artifact(protocol_id=CHAIN)]},
    {'cost_estimates': []}, {'cost_estimates': {CHAIN: calibration()}},
    {'cost_estimates': {LOCK: calibration(0)}}, {'cost_estimates': {LOCK: calibration(True)}},
    {'cost_estimates': {LOCK: calibration(seconds=float('nan'))}},
    {'cost_estimates': {LOCK: calibration(seconds=-1.)}},
    {'cost_estimates': {LOCK: calibration(10, 1e308)}},
    {'maximum_serial_seconds': False}, {'maximum_serial_seconds': float('inf')},
    {'acceptance_targets': {}},
    {'acceptance_targets': [dict(protocol_id=LOCK, gate='invented gate', metric='x', operator='<=', threshold=1., unit='MHz')]},
    {'acceptance_targets': [dict(protocol_id=LOCK, gate='gate', metric='x', operator=[], threshold=1., unit='MHz')]},
])
def test_invalid_requests_are_rejected(update):
    payload = request()
    payload.update(update)
    with pytest.raises((ValueError, KeyError)):
        build_scientific_plan(payload)


def test_no_scientific_owner_import_or_artifact_read(monkeypatch):
    import builtins

    real_import = builtins.__import__
    real_open = Path.open
    def guarded_import(name, *args, **kwargs):
        if name.startswith(('matrix_link', 'matrix_architect', 'matrix_trinity', 'matrix_rovib', 'matrix_smith')):
            pytest.fail(f'Planner imported a scientific owner: {name}')
        return real_import(name, *args, **kwargs)
    def guarded_open(path, *args, **kwargs):
        if str(path).startswith('/not-opened/'):
            pytest.fail('Planner attempted to open scientific input data')
        return real_open(path, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded_import)
    monkeypatch.setattr(Path, 'open', guarded_open)
    plan = build_scientific_plan(request(available_artifacts=[artifact()]))
    assert plan['status'] == 'proposed_for_review'


@pytest.mark.parametrize('content', [
    '{"schema":"x","schema":"y","objective":"x"}',
    '{"objective":NaN}', '{"objective":Infinity}', 'not JSON', '['*20,
    json.dumps(request(acceptance_targets=[dict(protocol_id=LOCK, gate='gate', metric='x',
                                               operator=[], threshold=1., unit='MHz')])),
])
def test_cli_rejects_malformed_json(tmp_path, capsys, content):
    path = tmp_path/'bad.json'
    path.write_text(content)
    with pytest.raises(SystemExit) as caught:
        main([str(path)])
    assert caught.value.code == 2
    assert 'KEYMAKER planning:' in capsys.readouterr().err


def test_cli_bounded_input_and_missing_file(tmp_path, capsys):
    path = tmp_path/'large.json'
    path.write_bytes(b' '*(1024*1024+1))
    for name in (path, tmp_path/'missing.json'):
        with pytest.raises(SystemExit) as caught:
            main([str(name)])
        assert caught.value.code == 2
    assert '1 MiB' in capsys.readouterr().err


def test_module_cli_end_to_end(tmp_path):
    path = tmp_path/'request.json'
    path.write_text(json.dumps(request()))
    result = subprocess.run([sys.executable, '-m', 'matrix_core.scientific_planning', str(path)],
                            cwd=tmp_path, env=os.environ.copy(), text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == build_scientific_plan(request())
    assert result.stderr == ''


def test_formal_request_schema_and_console_registration():
    root = Path(matrix_core.__file__).parent
    schema = json.loads((root/'schemas/scientific-plan-request-v1.schema.json').read_text())
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(request(cost_estimates={LOCK: calibration()}))
    config = tomllib.loads((root.parents[1]/'pyproject.toml').read_text())
    assert config['project']['scripts']['matrix-keymaker-plan'] == 'matrix_core.scientific_planning:main'
