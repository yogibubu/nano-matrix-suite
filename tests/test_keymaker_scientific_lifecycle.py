"""Functional lifecycle tests; scientific decisions/timings are synthetic fixtures."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from threading import Barrier
from types import SimpleNamespace

import pytest

from matrix_core._scientific_records import read_json, seal, verify
from matrix_core.artifact_integrity import artifact_digest
from matrix_core.protocol_library import load_keymaker_protocol_library
from matrix_core.scientific_artifacts import ScientificArtifactRegistry
from matrix_core.scientific_campaign import ScientificCampaign, capture_runtime_snapshot
from matrix_core.scientific_costs import ExecutionTimer, build_calibrated_plan, calibrate_cost, validate_measurements
from matrix_core.scientific_evidence import evaluate_scientific_plan, register_owner_evidence
from matrix_core.scientific_lifecycle import main
from matrix_core.scientific_planning import SCIENTIFIC_REQUEST_SCHEMA, build_scientific_plan
from matrix_core.scientific_validation import ScientificValidationRecord
from matrix_gui.keymaker_remote_execution import REMOTE_KEYMAKER_EXECUTION_SCHEMA, RemoteKeymakerError, run_remote_keymaker_job
from matrix_gui.keymaker_scientific_recovery import _localize_collected, capture_remote_resume_handle, recover_remote_job

LIBRARY = load_keymaker_protocol_library()
PROTOCOL = 'lock-rovibrational-workflow.v1'


def context(root, protocol=PROTOCOL):
    root.mkdir(parents=True, exist_ok=True)
    identity = dict(molecule_id='synthetic-molecule', isotopologue_id='12C-1H', electronic_state='S0',
                    method='synthetic-method', basis='none', coordinate_frame='fixed-origin',
                    geometry_sha256='1'*64, atom_order_sha256='2'*64,
                    units={'energy': 'hartree', 'coordinates': 'angstrom'})
    registry = ScientificArtifactRegistry(root/'project', library=LIBRARY)
    campaign = ScientificCampaign(registry)
    code = root/'code.py'
    code.write_text('synthetic implementation\n')
    runtime_args = dict(code_files={'owner': str(code)}, backend_files={}, backend_name='synthetic',
                        backend_version='1', dependencies=['matrix-core'], configuration={'workers': 1})
    runtime = capture_runtime_snapshot(**runtime_args)
    request = dict(schema=SCIENTIFIC_REQUEST_SCHEMA, objective='Synthetic lifecycle qualification', protocol_id=protocol)
    manifest = LIBRARY.resolve(protocol)
    request['acceptance_targets'] = [dict(protocol_id=protocol, gate=manifest.gates[0],
                                          metric='residual', operator='<=', threshold=1e-6, unit='MHz')]
    plan = build_scientific_plan(request, library=LIBRARY)
    bindings = {}
    for item in manifest.inputs:
        if item.required:
            record = registry.register_json({'synthetic-input': item.name}, artifact_schema=item.schema,
                                             identity=identity, protocol_id=protocol, run_id='input-acquisition', role='input')
            bindings[item.name] = record['artifact_id']
    specification = dict(plan=plan, protocol_id=protocol, parameters={'synthetic': True},
                         input_bindings=bindings, input_identities={name: identity for name in bindings},
                         output_identity=identity, runtime=runtime)
    return SimpleNamespace(root=root, identity=identity, registry=registry, campaign=campaign,
                           runtime=runtime, runtime_args=runtime_args, request=request, plan=plan,
                           manifest=manifest, spec=specification, protocol=protocol)


@pytest.fixture
def ctx(tmp_path):
    return context(tmp_path)


def outputs(ctx, run_id):
    return {item.name: ctx.registry.register_json({'synthetic-output': item.name, 'run_id': run_id},
             artifact_schema=item.schema, identity=ctx.identity, protocol_id=ctx.protocol,
             run_id=run_id, role='output')['artifact_id'] for item in ctx.manifest.outputs if item.required}


def evidence(ctx, run_id, bound, *, passed=True, value=1e-8, unit='MHz', metric='residual'):
    result = []
    for criterion in ctx.plan['acceptance_criteria']:
        if criterion['protocol_id'] != ctx.protocol:
            continue
        validation = ScientificValidationRecord(owner=ctx.manifest.owner_operation,
                       subject=criterion['criterion_id'], passed=passed, metrics={metric: value})
        result.append(register_owner_evidence(ctx.registry, plan=ctx.plan,
            criterion_id=criterion['criterion_id'], validation=validation, metric_units={metric: unit},
            source_artifact_ids=list(bound.values()), identity=ctx.identity, run_id=run_id)['artifact_id'])
    return result


def identities(ctx):
    return {step['protocol_id']: ctx.identity for step in ctx.plan['steps']}


def review(ctx, ids):
    return evaluate_scientific_plan(ctx.plan, ctx.registry, evidence_ids=ids, expected_identities=identities(ctx))


def measures(seconds=10., **updates):
    return dict(elapsed_seconds=seconds, cpu_seconds=None, peak_memory_bytes=1000,
                work_units=2, unit='synthetic evaluation', workload={'atoms': 2},
                measurement_scope='synthetic owner-reported job', **updates)


def complete(ctx, seconds=10.):
    run = ctx.campaign.prepare(**ctx.spec)
    ctx.campaign.start(run['run_id'])
    bound = outputs(ctx, run['run_id'])
    ids = evidence(ctx, run['run_id'], bound)
    return ctx.campaign.complete(run['run_id'], plan=ctx.plan, outputs=bound, evidence_ids=ids,
                                 expected_identities=identities(ctx), measurements=measures(seconds))


def calibration_args(ctx):
    return dict(protocol_id=ctx.protocol, runtime=ctx.runtime, workload={'atoms': 2},
                work_units=4, unit='synthetic evaluation', measurement_scope='synthetic owner-reported job')


def test_registry_snapshot_persistence_and_digest(ctx):
    source = ctx.root/'mutable.json'
    source.write_text('{"original":true}')
    record = ctx.registry.register(source, artifact_schema='fixture.v1', identity=ctx.identity,
                                    protocol_id=ctx.protocol, run_id='run-fixture', role='input')
    source.write_text('changed')
    reopened = ScientificArtifactRegistry(ctx.registry.ledger.workspace.root, library=LIBRARY)
    assert reopened.path(record['artifact_id']).read_text() == '{"original":true}'
    assert reopened.get(record['artifact_id']) == record
    assert reopened.ledger.verify().valid
    planned = reopened.planning_input(record['artifact_id'], name='fixture', protocol_id=ctx.protocol,
                                      expected_identity=ctx.identity, artifact_schema='fixture.v1')
    assert planned['reference'] == str(reopened.path(record['artifact_id']))


@pytest.mark.parametrize('field,value', [('molecule_id', 'other'), ('isotopologue_id', '13C-1H'),
    ('electronic_state', 'S1'), ('method', 'other-method'), ('basis', 'other-basis'),
    ('coordinate_frame', 'rotated'), ('geometry_sha256', '3'*64), ('atom_order_sha256', '4'*64),
    ('units', {'energy': 'MHz'})])
def test_registry_rejects_every_scientific_identity_mismatch(ctx, field, value):
    identifier = next(iter(ctx.spec['input_bindings'].values()))
    wrong = {**ctx.identity, field: value}
    with pytest.raises(ValueError, match='incompatible'):
        ctx.registry.get(identifier, expected_identity=wrong)


def test_registry_detects_byte_and_ledger_tampering(ctx):
    identifier = next(iter(ctx.spec['input_bindings'].values()))
    path = ctx.registry.path(identifier)
    path.write_text('corrupt bytes')
    with pytest.raises(ValueError, match='altered'):
        ctx.registry.get(identifier)
    ctx.registry.ledger.path.write_text(ctx.registry.ledger.path.read_text().replace('input-acquisition', 'tampered'))
    with pytest.raises(ValueError, match='provenance'):
        ctx.registry.records()


@pytest.mark.parametrize('protocol', ['link-sycart-hessian.v1', 'sati-harmonic-vibronic.v1', PROTOCOL])
def test_tool_owned_evidence_link_sati_lock(tmp_path, protocol):
    c = context(tmp_path, protocol)
    run = complete(c)
    assert run['status'] == 'completed'
    assert all(g['status'] == 'passed' for g in run['review']['criteria'] if g['protocol_id'] == protocol)
    assert c.campaign.reuse_decision(run['run_id'], **c.spec)['reusable'] is True


@pytest.mark.parametrize('passed,value,unit,metric,expected', [
    (True, 1e-8, 'MHz', 'residual', 'passed'), (False, 1e-8, 'MHz', 'residual', 'failed'),
    (True, 1e-3, 'MHz', 'residual', 'failed'), (True, 1e-8, 'hartree', 'residual', 'failed'),
    (True, 1e-8, 'MHz', 'different_metric', 'unverified'),
])
def test_owner_decision_targets_units_and_missing_metrics(ctx, passed, value, unit, metric, expected):
    bound = outputs(ctx, 'run-owner')
    ids = evidence(ctx, 'run-owner', bound, passed=passed, value=value, unit=unit, metric=metric)
    result = review(ctx, ids)
    assert result['status'] == expected
    assert result['criteria'][0]['status'] == expected
    assert result['physical_accuracy_certified'] is False
    assert result['execution_authorized'] is False


def test_missing_and_conflicting_evidence(ctx):
    assert review(ctx, [])['status'] == 'unverified'
    one = evidence(ctx, 'one', outputs(ctx, 'one'))
    two = evidence(ctx, 'two', outputs(ctx, 'two'))
    assert review(ctx, one+two)['status'] == 'failed'
    with pytest.raises(ValueError, match='distinct'):
        review(ctx, one+one)


def test_evidence_rejects_wrong_owner_and_wrong_plan(ctx):
    bound = outputs(ctx, 'run-owner')
    criterion = ctx.plan['acceptance_criteria'][0]['criterion_id']
    wrong = ScientificValidationRecord(owner='WRONG', subject=criterion, passed=True, metrics={'residual': 1e-8})
    with pytest.raises(ValueError, match='owner'):
        register_owner_evidence(ctx.registry, plan=ctx.plan, criterion_id=criterion, validation=wrong,
            metric_units={'residual': 'MHz'}, source_artifact_ids=list(bound.values()), identity=ctx.identity, run_id='run-owner')
    ids = evidence(ctx, 'run-owner', bound)
    altered = deepcopy(ctx.plan)
    altered['steps'][0]['owner_api'] = 'forged.owner'
    altered.pop('plan_sha256')
    altered = seal(altered, 'plan_sha256')
    with pytest.raises(ValueError, match='frozen protocol'):
        evaluate_scientific_plan(altered, ctx.registry, evidence_ids=ids, expected_identities=identities(ctx))


def test_campaign_reopen_completion_and_scientific_reuse(ctx):
    run = complete(ctx)
    reopened = ScientificCampaign(ScientificArtifactRegistry(ctx.registry.ledger.workspace.root, library=LIBRARY))
    assert reopened.get(run['run_id']) == run
    assert reopened.reuse_decision(run['run_id'], **ctx.spec)['action'] == 'reuse_verified_outputs'
    updated = deepcopy(ctx.request)
    updated.update(objective='Different wording only', cost_estimates={ctx.protocol: dict(work_units=1,
        unit='workflow', seconds_per_unit=10., calibration_reference='fixture')})
    specification = {**ctx.spec, 'plan': build_scientific_plan(updated, library=LIBRARY)}
    decision = reopened.reuse_decision(run['run_id'], **specification)
    assert decision['reusable'] is True
    assert decision['evidence_plan_sha256'] != decision['requested_plan_sha256']


@pytest.mark.parametrize('change', ['parameters', 'runtime', 'targets', 'output_identity', 'input'])
def test_reuse_invalidates_changed_scientific_requirements(ctx, change):
    run = complete(ctx)
    spec = deepcopy(ctx.spec)
    if change == 'parameters':
        spec['parameters']['different'] = True
    elif change == 'runtime':
        ctx.root.joinpath('code.py').write_text('changed implementation')
        spec['runtime'] = capture_runtime_snapshot(**ctx.runtime_args)
    elif change == 'targets':
        updated = deepcopy(ctx.request)
        updated['acceptance_targets'][0]['threshold'] = 1e-9
        spec['plan'] = build_scientific_plan(updated, library=LIBRARY)
    elif change == 'output_identity':
        spec['output_identity'] = {**spec['output_identity'], 'electronic_state': 'S1'}
    else:
        name = next(iter(spec['input_bindings']))
        schema = ctx.registry.get(spec['input_bindings'][name])['artifact_schema']
        record = ctx.registry.register_json({'new': 'input'}, artifact_schema=schema, identity=ctx.identity,
                                             protocol_id=ctx.protocol, run_id='new-input', role='input')
        spec['input_bindings'][name] = record['artifact_id']
    assert ctx.campaign.reuse_decision(run['run_id'], **spec)['reusable'] is False


def test_corrupt_output_prevents_reuse(ctx):
    run = complete(ctx)
    ctx.registry.path(next(iter(run['outputs'].values()))).write_text('corrupt')
    assert ctx.campaign.reuse_decision(run['run_id'], **ctx.spec)['reusable'] is False


def test_state_transitions_and_failed_evidence_block_completion(ctx):
    run = ctx.campaign.prepare(**ctx.spec)
    identifier = run['run_id']
    assert ctx.campaign.reuse_decision(identifier, **ctx.spec)['action'] == 'await_execution_authorization'
    ctx.campaign.start(identifier)
    ctx.campaign.interrupt(identifier, reason='lost monitor', unknown=True)
    assert ctx.campaign.reuse_decision(identifier, **ctx.spec)['action'] == 'inspect_checkpoint'
    bound = outputs(ctx, identifier)
    ids = evidence(ctx, identifier, bound, passed=False)
    with pytest.raises(ValueError, match='all owner criteria'):
        ctx.campaign.complete(identifier, plan=ctx.plan, outputs=bound, evidence_ids=ids,
                              expected_identities=identities(ctx), measurements=measures())
    ctx.campaign.fail(identifier, reason='owner gate failed')
    with pytest.raises(ValueError):
        ctx.campaign.start(identifier)
    assert ctx.campaign.get(identifier)['status'] == 'failed'


def test_concurrent_start_has_one_winner(ctx):
    identifier = ctx.campaign.prepare(**ctx.spec)['run_id']
    barrier = Barrier(2)
    def start():
        barrier.wait(timeout=10)
        try:
            ctx.campaign.start(identifier)
            return 'started'
        except ValueError:
            return 'rejected'
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(start) for _ in range(2)]
        assert sorted(f.result(timeout=15) for f in futures) == ['rejected', 'started']
    assert ctx.registry.ledger.verify().valid


def test_empirical_costs_and_automatic_plan(ctx):
    for seconds in (10., 20., 30.):
        complete(ctx, seconds)
    result = calibrate_cost(ctx.campaign, **calibration_args(ctx))
    assert result['status'] == 'empirical_estimate'
    assert result['seconds_per_unit'] == 10.
    assert result['estimated_seconds'] == 40.
    assert result['observed_range_seconds'] == [20., 60.]
    assert result['observed_peak_memory_bytes'] == 1000
    parameters = calibration_args(ctx)
    parameters.pop('protocol_id')
    bundle = build_calibrated_plan(ctx.request, ctx.campaign, workloads={ctx.protocol: parameters})
    assert bundle['plan']['cost']['total_serial_seconds'] == 40.
    assert bundle['plan']['steps'][0]['cost']['calibration_reference'].endswith(result['calibration_sha256'])
    verify(bundle, 'bundle_sha256', 'matrix.keymaker.calibrated_plan.v1')
    ctx.registry.path(next(iter(ctx.campaign.runs()[0]['outputs'].values()))).write_text('corrupt')
    rejected = calibrate_cost(ctx.campaign, **calibration_args(ctx))
    assert rejected['status'] == 'insufficient_samples'
    assert len(rejected['excluded']) == 1


@pytest.mark.parametrize('change', ['runtime', 'workload', 'measurement_scope', 'unit'])
def test_calibration_excludes_incompatible_conditions(ctx, change):
    complete(ctx)
    parameters = calibration_args(ctx)
    if change == 'runtime':
        ctx.root.joinpath('code.py').write_text('different implementation')
        parameters['runtime'] = capture_runtime_snapshot(**ctx.runtime_args)
    elif change == 'workload':
        parameters['workload'] = {'atoms': 3}
    else:
        parameters[change] = 'different'
    result = calibrate_cost(ctx.campaign, **parameters)
    assert result['status'] == 'insufficient_samples'
    assert result['estimated_seconds'] is None
    assert len(result['excluded']) == 1


def test_timer_and_invalid_measurements():
    timer = ExecutionTimer()
    with pytest.raises(ValueError):
        timer.measurements(work_units=1, unit='operation', workload={'fixture': 1})
    with timer:
        sum(range(1000))
    record = timer.measurements(work_units=1, unit='operation', workload={'fixture': 1})
    assert record['elapsed_seconds'] > 0
    assert record['peak_memory_bytes'] is None
    for field, value in [('elapsed_seconds', float('nan')), ('work_units', True), ('peak_memory_bytes', -1)]:
        bad = measures()
        bad[field] = value
        with pytest.raises(ValueError):
            validate_measurements(bad)


class Transport:
    def __init__(self, runtime):
        self.runtime, self.remote_hash, self.status = runtime, 'a'*64, 'RUNNING'
        self.calls, self.fail = [], False

    def __call__(self, command, **_):
        self.calls.append(command)
        if self.fail:
            raise OSError('synthetic disconnected transport')
        if command[0] == 'scp':
            path = Path(command[-1])
            (path/'outputs').mkdir()
            (path/'outputs/data.json').write_text('{"synthetic":true}')
            (path/'result.json').write_text(json.dumps({'output': '/srv/jobs/keymaker-fixture/outputs/data.json'}))
            (path/'job.log').write_text('synthetic result')
            output = ''
        elif 'capture_runtime_snapshot' in command[-1]:
            output = json.dumps(self.runtime)
        elif 'artifact_digest' in command[-1]:
            output = self.remote_hash
        elif 'if test -f' in command[-1]:
            output = self.status
        else:
            pytest.fail(f'Unexpected remote operation: {command}')
        assert 'nohup' not in command[-1]
        return subprocess.CompletedProcess(command, 0, output, '')


def remote(ctx):
    source = ctx.root/'request.json'
    source.write_text('{"synthetic":true}')
    transport = Transport(ctx.runtime)
    metadata = dict(schema=REMOTE_KEYMAKER_EXECUTION_SCHEMA, request_sha256=artifact_digest(source),
                    remote_request_sha256=transport.remote_hash, host='test-host', remote_job_dir='/srv/jobs/keymaker-fixture',
                    job='keymaker-fixture', pid='123', command=['python', '-m', 'synthetic'])
    path = ctx.root/'metadata.json'
    path.write_text(json.dumps(metadata))
    handle = capture_remote_resume_handle(path, request_path=source, remote_python='/venv/bin/python',
               snapshot_request=ctx.runtime_args, expected_runtime=ctx.runtime, runner=transport)
    return source, transport, handle


@pytest.mark.parametrize('remote_status,expected', [('RUNNING', 'running'), ('LOST', 'unknown'),
                                                    ('FINISHED 0', 'finished'), ('FINISHED 3', 'failed')])
def test_remote_reattach_never_resubmits(ctx, remote_status, expected):
    source, transport, handle = remote(ctx)
    transport.status = remote_status
    result = recover_remote_job(handle, request_path=source, runner=transport)
    assert result['status'] == expected
    assert result['resubmitted'] is False
    assert result['execution_authorized'] is False
    assert not any(command[0] == 'scp' for command in transport.calls)
    spec = deepcopy(ctx.spec)
    spec['parameters'].update(execution_request_sha256=handle['request_sha256'], execution_command=handle['command'])
    identifier = ctx.campaign.prepare(**spec)['run_id']
    ctx.campaign.start(identifier, remote_handle=handle)
    ctx.campaign.interrupt(identifier, reason='synthetic monitor interruption')
    assert ctx.campaign.reuse_decision(identifier, **spec)['action'] == 'reattach_existing_job'


def test_remote_collection_retains_raw_and_localized_results(ctx):
    source, transport, handle = remote(ctx)
    transport.status = 'FINISHED 0'
    target = ctx.root/'recovered'
    result = recover_remote_job(handle, request_path=source, destination=target, runner=transport)
    assert result['collected_directory'] == str(target)
    assert read_json(target/'result.json')['output'].startswith('/srv/jobs/')
    assert read_json(target/'localized-result.json')['output'] == str(target/'outputs/data.json')
    with pytest.raises(FileExistsError):
        recover_remote_job(handle, request_path=source, destination=target, runner=transport)


@pytest.mark.parametrize('change', ['local_request', 'remote_request', 'runtime', 'transport'])
def test_remote_recovery_rejects_changed_identity_and_preserves_unknown_state(ctx, change):
    source, transport, handle = remote(ctx)
    if change == 'local_request':
        source.write_text('changed')
    elif change == 'remote_request':
        transport.remote_hash = 'b'*64
    elif change == 'runtime':
        ctx.root.joinpath('code.py').write_text('changed')
        transport.runtime = capture_runtime_snapshot(**ctx.runtime_args)
    else:
        transport.fail = True
    with pytest.raises((ValueError, RemoteKeymakerError)):
        recover_remote_job(handle, request_path=source, runner=transport)


def test_lifecycle_cli_registry_review_and_module_entry(ctx, capsys):
    path = ctx.root/'arguments.json'
    path.write_text(json.dumps(dict(plan=ctx.plan, evidence_ids=[], expected_identities=identities(ctx))))
    assert main(['review', '--workspace', str(ctx.registry.ledger.workspace.root), '--request', str(path)]) == 0
    assert json.loads(capsys.readouterr().out)['status'] == 'unverified'
    result = subprocess.run([sys.executable, '-m', 'matrix_core.scientific_lifecycle', 'runs',
                             '--workspace', str(ctx.registry.ledger.workspace.root)],
                            text=True, capture_output=True, cwd=ctx.root, timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == []


@pytest.mark.parametrize('content', ['{"x":1,"x":2}', '{"x":NaN}', '{"x":1e999}', '[]'])
def test_lifecycle_cli_invalid_requests(tmp_path, content):
    path = tmp_path/'bad.json'
    path.write_text(content)
    with pytest.raises(SystemExit) as caught:
        main(['runtime', '--request', str(path)])
    assert caught.value.code == 2


def test_cli_complete_artifact_evidence_checkpoint_cycle(ctx, capsys):
    path = ctx.root/'cli-arguments.json'
    def call(action, arguments):
        path.write_text(json.dumps(arguments))
        assert main([action, '--workspace', str(ctx.registry.ledger.workspace.root), '--request', str(path)]) == 0
        return json.loads(capsys.readouterr().out)
    run = call('prepare', ctx.spec)
    identifier = run['run_id']
    assert call('start', {'run_id': identifier})['status'] == 'running'
    source = ctx.root/'owner-output.json'
    source.write_text('{"synthetic-owner-output":true}')
    output = ctx.manifest.outputs[0]
    record = call('register-artifact', dict(source=str(source), artifact_schema=output.schema,
        identity=ctx.identity, protocol_id=ctx.protocol, run_id=identifier, role='output'))
    bound = {output.name: record['artifact_id']}
    ids = []
    for gate in ctx.plan['acceptance_criteria']:
        validation = ScientificValidationRecord(owner='LOCK', subject=gate['criterion_id'],
                                                 passed=True, metrics={'residual': 1e-8})
        record = call('register-evidence', dict(plan=ctx.plan, criterion_id=gate['criterion_id'],
            validation=validation.to_dict(), metric_units={'residual': 'MHz'},
            source_artifact_ids=list(bound.values()), identity=ctx.identity, run_id=identifier))
        ids.append(record['artifact_id'])
    assert call('review', dict(plan=ctx.plan, evidence_ids=ids, expected_identities=identities(ctx)))['status'] == 'passed'
    assert call('complete', dict(run_id=identifier, plan=ctx.plan, outputs=bound, evidence_ids=ids,
        expected_identities=identities(ctx), measurements=measures()))['status'] == 'completed'
    assert call('reuse', dict(run_id=identifier, **ctx.spec))['reusable'] is True
    assert call('calibrate', calibration_args(ctx))['status'] == 'insufficient_samples'


def test_costs_unknown_without_samples_and_manual_estimates_preserved(ctx):
    parameters = calibration_args(ctx)
    parameters.pop('protocol_id')
    bundle = build_calibrated_plan(ctx.request, ctx.campaign, workloads={ctx.protocol: parameters})
    assert bundle['plan']['cost']['total_serial_seconds'] is None
    assert bundle['calibrations'][0]['status'] == 'insufficient_samples'
    request = deepcopy(ctx.request)
    manual = dict(work_units=1, unit='workflow', seconds_per_unit=7., calibration_reference='explicit-owner-estimate')
    request['cost_estimates'] = {ctx.protocol: manual}
    result = build_calibrated_plan(request, ctx.campaign, workloads={ctx.protocol: parameters})
    assert result['calibrations'] == []
    assert result['plan']['request']['cost_estimates'][ctx.protocol] == manual


def test_source_artifact_from_another_run_is_rejected(ctx):
    bound = outputs(ctx, 'another-run')
    with pytest.raises(ValueError, match='same protocol and run'):
        evidence(ctx, 'intended-run', bound)


def test_concurrent_artifact_registrations_preserve_ledger(ctx):
    def register(index):
        return ctx.registry.register_json({'same': 'bytes'}, artifact_schema='fixture.v1',
                   identity=ctx.identity, protocol_id=ctx.protocol, run_id=f'parallel-{index}', role='input')
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(register, range(8)))
    assert len({record['artifact_id'] for record in records}) == 8
    assert len({record['content_sha256'] for record in records}) == 1
    assert ctx.registry.ledger.verify().valid
    assert all(ctx.registry.get(record['artifact_id']) == record for record in records)


def test_localization_rejects_paths_escaping_the_recovered_tree(tmp_path):
    staging = tmp_path/'staging'
    staging.mkdir()
    (tmp_path/'secret').write_text('outside the job')
    remote_path = '/srv/job/../secret'
    assert _localize_collected(remote_path, remote_job='/srv/job', staging=staging,
                               target=tmp_path/'target') == remote_path


def test_remote_legacy_metadata_is_not_silently_adopted(ctx):
    source, transport, _ = remote(ctx)
    path = ctx.root/'metadata.json'
    metadata = read_json(path)
    metadata.pop('request_sha256')
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='legacy'):
        capture_remote_resume_handle(path, request_path=source, remote_python='/venv/bin/python',
            snapshot_request=ctx.runtime_args, expected_runtime=ctx.runtime, runner=transport)


@pytest.mark.parametrize('status', ['FINISHED -1', 'FINISHED not-an-integer', 'unexpected'])
def test_remote_malformed_status_rejected(ctx, status):
    source, transport, handle = remote(ctx)
    transport.status = status
    with pytest.raises(ValueError):
        recover_remote_job(handle, request_path=source, runner=transport)


def test_remote_submission_refuses_changed_original_request(tmp_path, monkeypatch):
    monkeypatch.delenv('MATRIX_CALCULATION_AUTHORIZATION_BUNDLE', raising=False)
    request = tmp_path/'request.json'
    request.write_text(json.dumps({'expected_result': str(tmp_path/'result.json')}))
    commands = []
    def runner(command, **_):
        commands.append(command)
        if command[0] == 'ssh' and command[-1].startswith('python3 -c'):
            return subprocess.CompletedProcess(command, 0, '/srv/reference\n', '')
        if command[0] == 'scp' and any('remote-keymaker-request.json' in part for part in command):
            request.write_text('{"changed":true}')
        assert 'nohup' not in command[-1]
        return subprocess.CompletedProcess(command, 0, '', '')
    with pytest.raises(RemoteKeymakerError, match='changed during remote staging'):
        run_remote_keymaker_job(request, ['python', '-m', 'synthetic'],
            target=dict(name='synthetic', host='test-host', qualified=True), runner=runner)
    assert not any('nohup' in command[-1] for command in commands)
