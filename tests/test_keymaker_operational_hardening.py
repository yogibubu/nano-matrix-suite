"""Persistent process identity, automatic native evidence and permanent regressions."""
from copy import deepcopy
import json
import os
import subprocess
import sys
import time

import pytest

from matrix_core._scientific_records import fingerprint, read_json, seal
from matrix_core.artifact_integrity import artifact_digest
from matrix_core.atomic_io import atomic_json_write
from matrix_core.persistent_job import inspect_job, process_start
from matrix_core.scientific_regression import run_regressions


@pytest.fixture
def running_job(tmp_path):
    request = tmp_path/'request.json'
    request.write_text('{"fixture":true}')
    token = 'test-persistent-attempt'
    command = [sys.executable, '-c', 'import json,time;time.sleep(1.2);open("result.json","w").write(json.dumps({"done":True}))']
    parameters = dict(token=token, request_sha256=artifact_digest(request), command_identity_sha256=fingerprint(command))
    process = subprocess.Popen([sys.executable, '-m', 'matrix_core.persistent_job', 'run',
        '--directory', str(tmp_path), '--token', token, '--request-sha256', parameters['request_sha256'],
        '--command-identity-sha256', parameters['command_identity_sha256'], '--', *command],
        cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic()+10
    while not (tmp_path/'heartbeat.json').exists():
        if process.poll() is not None:
            pytest.fail(str(process.communicate()))
        if time.monotonic() > deadline:
            process.kill(); pytest.fail('supervisor did not publish identity and heartbeat')
        time.sleep(.02)
    yield tmp_path, process, parameters
    if process.poll() is None:
        process.wait(timeout=10)


def test_live_supervisor_identity_heartbeat_completion_and_duplicate_refusal(running_job):
    directory, process, parameters = running_job
    status = inspect_job(directory, **parameters)
    assert status['status'] == 'running'
    assert status['identity']['pid'] == process.pid
    assert status['heartbeat_age_seconds'] < 3
    assert process.wait(timeout=10) == 0
    finished = inspect_job(directory, **parameters)
    assert finished['status'] == 'finished'
    assert finished['completion']['result_sha256'] == artifact_digest(directory/'result.json')
    duplicate = subprocess.run([sys.executable, '-m', 'matrix_core.persistent_job', 'run',
        '--directory', str(directory), '--token', parameters['token'],
        '--request-sha256', parameters['request_sha256'],
        '--command-identity-sha256', parameters['command_identity_sha256'], '--', sys.executable, '-c', 'raise RuntimeError("must not run")'],
        cwd=directory, text=True, capture_output=True, timeout=10)
    assert duplicate.returncode != 0
    assert read_json(directory/'result.json') == {'done': True}


@pytest.mark.parametrize('parameter', ['token', 'request_sha256', 'command_identity_sha256'])
def test_live_supervisor_rejects_another_attempt(running_job, parameter):
    directory, _, parameters = running_job
    wrong = dict(parameters)
    wrong[parameter] = 'wrong' if parameter == 'token' else 'f'*64
    with pytest.raises(ValueError, match='identity mismatch'):
        inspect_job(directory, **wrong)


def test_completion_result_tampering_rejected(running_job):
    directory, process, parameters = running_job
    process.wait(timeout=10)
    (directory/'result.json').write_text('changed')
    with pytest.raises(ValueError, match='changed'):
        inspect_job(directory, **parameters)


def test_dead_supervisor_and_reused_pid_do_not_look_running(running_job):
    directory, process, parameters = running_job
    process.wait(timeout=10)
    (directory/'completion.json').unlink()
    identity = read_json(directory/'identity.json')
    identity.pop('identity_sha256')
    identity.update(pid=os.getpid(), process_start='not-this-process-start')
    atomic_json_write(directory/'identity.json', seal(identity, 'identity_sha256'))
    assert inspect_job(directory, **parameters)['status'] == 'unknown'
    identity['process_start'] = process_start(os.getpid())
    atomic_json_write(directory/'identity.json', seal(identity, 'identity_sha256'))
    assert inspect_job(directory, **parameters)['status'] == 'unknown'  # No process-held attempt lock.


def test_live_but_stale_heartbeat_is_distinguished(running_job):
    directory, _, parameters = running_job
    time.sleep(.02)
    assert inspect_job(directory, stale_seconds=1e-6, **parameters)['status'] == 'stale'


def test_permanent_regressions_emit_real_owner_metrics_and_reuse(tmp_path):
    result = run_regressions(tmp_path/'first')
    assert result['passed']
    assert len(result['lock_owner_evidence_ids']) == 4
    assert all(result['owner_observation_ids'][owner] for owner in ('link', 'sati'))
    assert result['reuse']['reusable'] is True
    assert result['checks']['sati_harmonic_ground']['absolute_error'] < 1e-7
    assert result['checks']['lock_rigid_j1_first']['absolute_error'] < 1e-7
    compared = run_regressions(tmp_path/'second', previous_report=tmp_path/'first/benchmark.json',
        maximum_time_ratio=100., maximum_memory_ratio=100.)
    assert compared['passed']
    assert compared['performance']['status'] == 'passed'
    assert compared['performance']['time_ratio'] > 0
    baseline = deepcopy(result)
    baseline['performance']['elapsed_seconds'] = 1e-12
    path = tmp_path/'tight-baseline.json'
    path.write_text(json.dumps(baseline))
    failed = run_regressions(tmp_path/'third', previous_report=path, maximum_time_ratio=1.)
    assert not failed['passed']
    assert failed['performance']['status'] == 'failed'
