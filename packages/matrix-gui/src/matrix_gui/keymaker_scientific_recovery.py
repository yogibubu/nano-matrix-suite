"""Reattach to an existing KEYMAKER SSH job without submitting a new one."""
from __future__ import annotations

from pathlib import Path
import re
import shlex
import subprocess
import tempfile

from matrix_core._scientific_records import canonical, read_json, seal, text, verify
from matrix_core.artifact_integrity import artifact_digest
from matrix_core.atomic_io import atomic_json_write
from matrix_core.scientific_campaign import RUNTIME_SNAPSHOT_SCHEMA

from .keymaker_remote_execution import (
    REMOTE_KEYMAKER_EXECUTION_SCHEMA, _persistent_status, _remote_status, _run_checked, _ssh,
)

REMOTE_RESUME_HANDLE_SCHEMA = 'matrix.keymaker.remote_resume_handle.v1'


def _localize_collected(value, *, remote_job, staging, target):
    if isinstance(value, dict):
        return {key: _localize_collected(child, remote_job=remote_job, staging=staging, target=target)
                for key, child in value.items()}
    if isinstance(value, list):
        return [_localize_collected(child, remote_job=remote_job, staging=staging, target=target) for child in value]
    prefix = remote_job.rstrip('/')+'/'
    if isinstance(value, str) and value.startswith(prefix):
        candidate = (staging/value[len(prefix):]).resolve()
        if candidate.is_relative_to(staging.resolve()) and candidate.is_file():
            return str(target/candidate.relative_to(staging.resolve()))
    return value


def _host(host):
    if not isinstance(host, str) or host.startswith('-') or re.fullmatch(r'[A-Za-z0-9_@.:-]+', host) is None:
        raise ValueError('invalid SSH host')
    return host


def _location(job, directory, pid):
    if (not isinstance(directory, str) or re.fullmatch(r'/[A-Za-z0-9_./-]+', directory) is None
            or '..' in directory.split('/')):
        raise ValueError('recovery requires a canonical absolute remote job path without spaces')
    if not isinstance(job, str) or re.fullmatch(r'[A-Za-z0-9_-]+', job) is None:
        raise ValueError('invalid remote job identifier')
    if not str(pid).isdecimal() or int(pid) < 1:
        raise ValueError('remote metadata requires a positive PID')


def _request_digest(host, remote_python, directory, *, ssh_executable, runner):
    program = ('import sys; from matrix_core.artifact_integrity import artifact_digest; '
               'print(artifact_digest(sys.argv[1]))')
    script = shlex.join((remote_python, '-c', program, directory+'/request.json'))
    return _run_checked(_ssh(ssh_executable, host, script), runner=runner,
                        context='verify remote request bytes').stdout.strip()


def probe_remote_runtime(host, *, remote_python, snapshot_request,
                         module_search_paths=(), ssh_executable='ssh', runner=subprocess.run):
    """Read actual code/backend/configuration identities on the target node."""
    _host(host)
    text(remote_python, 'remote_python')
    if not remote_python.startswith('/'):
        raise ValueError('remote_python must be an absolute remote interpreter path')
    program = ('import json,sys; sys.path[:0]=json.loads(sys.argv[2]); '
               'from matrix_core.scientific_campaign import capture_runtime_snapshot; '
               'print(json.dumps(capture_runtime_snapshot(**json.loads(sys.argv[1])),sort_keys=True))')
    script = shlex.join((remote_python, '-c', program, canonical(snapshot_request), canonical(list(module_search_paths))))
    result = _run_checked(_ssh(ssh_executable, host, script), runner=runner,
                           context='capture remote scientific runtime')
    # Strict JSON parsing through the same bounded reader used for stored records.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/'runtime.json'
        path.write_text(result.stdout)
        snapshot = read_json(path)
    return verify(snapshot, 'runtime_sha256', RUNTIME_SNAPSHOT_SCHEMA)


def capture_remote_resume_handle(metadata_path, *, request_path, remote_python, snapshot_request,
                                 expected_runtime, module_search_paths=(), ssh_executable='ssh', runner=subprocess.run):
    metadata = read_json(metadata_path)
    if not isinstance(metadata, dict) or metadata.get('schema') != REMOTE_KEYMAKER_EXECUTION_SCHEMA:
        raise ValueError('unsupported remote KEYMAKER metadata')
    request_hash = artifact_digest(request_path)
    if metadata.get('request_sha256') != request_hash:
        raise ValueError('remote metadata does not pin this request; legacy jobs need explicit manual reconciliation')
    host = _host(metadata['host'])
    directory = metadata['remote_job_dir']
    _location(metadata['job'], directory, metadata['pid'])
    verify(expected_runtime, 'runtime_sha256', RUNTIME_SNAPSHOT_SCHEMA)
    observed = probe_remote_runtime(host, remote_python=remote_python, snapshot_request=snapshot_request,
                                    module_search_paths=module_search_paths, ssh_executable=ssh_executable, runner=runner)
    if observed != expected_runtime:
        raise ValueError('remote runtime does not match the prepared campaign')
    remote_hash = _request_digest(host, remote_python, directory, ssh_executable=ssh_executable, runner=runner)
    if remote_hash != metadata.get('remote_request_sha256'):
        raise ValueError('staged remote request changed or is not pinned by the submission metadata')
    persistent = bool(metadata.get('persistent_identity', False))
    persistent_status = None
    if persistent:
        persistent_status = _persistent_status(host, directory, token=metadata['job_token'],
            request_sha256=remote_hash, command_identity_sha256=metadata['command_identity_sha256'],
            remote_python=remote_python, module_search_paths=module_search_paths,
            ssh_executable=ssh_executable, runner=runner)
        if persistent_status['status'] == 'starting':
            raise ValueError('job supervisor identity is not published yet; retry inspection')
    return seal(dict(schema=REMOTE_RESUME_HANDLE_SCHEMA, host=host, job=metadata['job'],
                     pid=str(metadata['pid']), remote_job_dir=directory,
                     request_sha256=request_hash, remote_request_sha256=remote_hash, remote_python=remote_python,
                     snapshot_request=snapshot_request, runtime=observed,
                     module_search_paths=list(module_search_paths), persistent_identity=persistent,
                     job_token=metadata.get('job_token'), command_identity_sha256=metadata.get('command_identity_sha256'),
                     identity_sha256=None if persistent_status is None else persistent_status['identity']['identity_sha256'],
                     command=metadata.get('command', [])), 'handle_sha256')


def recover_remote_job(handle, *, request_path, destination=None, ssh_executable='ssh',
                       scp_executable='scp', runner=subprocess.run):
    """Inspect once; optionally collect a finished job. Never launch or cancel it.

    Repeated calls are polling by the caller. SSH failures propagate rather than
    being interpreted as job failure or permission to resubmit. Collected bytes
    still require registry registration and owner evidence before scientific reuse.
    """
    verify(handle, 'handle_sha256', REMOTE_RESUME_HANDLE_SCHEMA)
    _host(handle['host'])
    _location(handle['job'], handle['remote_job_dir'], handle['pid'])
    if artifact_digest(request_path) != handle['request_sha256']:
        raise ValueError('the local scientific request changed since submission')
    current = probe_remote_runtime(handle['host'], remote_python=handle['remote_python'],
                                   snapshot_request=handle['snapshot_request'],
                                   module_search_paths=handle.get('module_search_paths', ()),
                                   ssh_executable=ssh_executable, runner=runner)
    if current != handle['runtime']:
        raise ValueError('remote code/backend/environment changed; reuse needs explicit reconciliation')
    if _request_digest(handle['host'], handle['remote_python'], handle['remote_job_dir'],
                       ssh_executable=ssh_executable, runner=runner) != handle['remote_request_sha256']:
        raise ValueError('remote scientific request changed since submission')
    persistent_status = None
    if handle.get('persistent_identity'):
        persistent_status = _persistent_status(handle['host'], handle['remote_job_dir'], token=handle['job_token'],
            request_sha256=handle['remote_request_sha256'], command_identity_sha256=handle['command_identity_sha256'],
            remote_python=handle['remote_python'], module_search_paths=handle.get('module_search_paths', ()),
            ssh_executable=ssh_executable, runner=runner)
        if persistent_status.get('identity', {}).get('identity_sha256') != handle['identity_sha256']:
            raise ValueError('persistent supervisor identity changed')
        state = persistent_status['status']
        remote_status = ('FINISHED '+str(persistent_status['completion']['exit_code'])
                         if state in {'finished', 'failed'} else 'RUNNING' if state == 'running' else 'LOST')
    else:
        remote_status = _remote_status(handle['host'], handle['remote_job_dir'], handle['pid'],
                                       ssh_executable=ssh_executable, runner=runner)
    result = dict(schema='matrix.keymaker.remote_recovery.v1', job=handle['job'],
                  handle_sha256=handle['handle_sha256'], status='unknown', exit_code=None,
                  collected_directory=None, execution_authorized=False, resubmitted=False)
    if persistent_status is not None:
        result['persistent_status'] = persistent_status
        if persistent_status['status'] == 'stale':
            result['status'] = 'stale'
    if remote_status == 'RUNNING':
        result['status'] = 'running'
    elif remote_status.startswith('FINISHED '):
        code = int(remote_status.partition(' ')[2])
        if code < 0:
            raise ValueError('invalid remote exit code')
        result.update(status='finished' if code == 0 else 'failed', exit_code=code)
        if destination is not None:
            target = Path(destination).expanduser().resolve()
            if target.exists():
                raise FileExistsError('recovery destination must be new; existing results are never overwritten')
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as directory:
                staging = Path(directory)/'job'
                staging.mkdir()
                _run_checked((scp_executable, '-r', f"{handle['host']}:{handle['remote_job_dir']}/.", str(staging)),
                             runner=runner, context='collect existing remote scientific job')
                if code == 0:
                    if persistent_status is not None and artifact_digest(staging/'result.json') != persistent_status['completion']['result_sha256']:
                        raise ValueError('collected result differs from the pinned completion')
                    payload = read_json(staging/'result.json')
                    localized = _localize_collected(payload, remote_job=handle['remote_job_dir'],
                                                     staging=staging, target=target)
                    atomic_json_write(staging/'localized-result.json', localized, allow_nan=False)
                staging.rename(target)
            result['collected_directory'] = str(target)
    elif remote_status != 'LOST':
        raise ValueError('unrecognized remote process state')
    return seal(result, 'recovery_sha256')
