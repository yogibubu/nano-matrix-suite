"""Launch one bounded analytic regression job, disconnect its monitor, and recover it."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import subprocess

from matrix_core._scientific_records import read_json, seal
from matrix_core.artifact_integrity import artifact_digest
from matrix_core.atomic_io import atomic_json_write
from matrix_gui.keymaker_remote_execution import RemoteKeymakerError, run_remote_keymaker_job
from matrix_gui.keymaker_scientific_recovery import (
    capture_remote_resume_handle, probe_remote_runtime, recover_remote_job,
)


def qualify(host, remote_root, remote_python, directory, *, resume=False):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=resume)
    def runner(command, **kwargs):
        if command[0] in {'ssh', 'scp'}:
            command = [command[0], '-o', 'ControlMaster=auto', '-o', 'ControlPersist=120',
                       '-o', 'ControlPath=/tmp/nano-matrix-qualification-%C', *command[1:]]
        return subprocess.run(command, **kwargs)
    if resume:
        handle = read_json(directory/'resume-handle.json')
        if handle['host'] != host:
            raise ValueError('resume host differs from the pinned handle')
        return _recover(directory, handle, runner=runner)
    request = directory/'request.json'
    atomic_json_write(request, dict(schema='matrix.keymaker.remote_regression_request.v1',
        expected_result=str(directory/'result.json'), recovery_window_seconds=12.))
    package = remote_root+'/packages/'
    paths = [package+'matrix-core/src']
    snapshot_request = dict(code_files={
        'persistent_job': package+'matrix-core/src/matrix_core/persistent_job.py',
        'scientific_regression': package+'matrix-core/src/matrix_core/scientific_regression.py',
        'owner_evidence': package+'matrix-core/src/matrix_core/owner_evidence.py',
        'link': package+'matrix-link/src/matrix_link/sonic_hessian.py',
        'sati': package+'matrix-trinity/src/matrix_trinity/vibronic_local_states.py',
        'lock': package+'matrix-rovib/src/matrix_rovib/lock_workflow.py'},
        backend_files={}, backend_name='controlled-LINK-SATI-LOCK', backend_version='regression-v1',
        dependencies=['numpy', 'scipy'], configuration={'workers': 1})
    runtime = probe_remote_runtime(host, remote_python=remote_python, snapshot_request=snapshot_request,
                                  module_search_paths=paths, runner=runner)
    target = dict(name='dedicated-operational-qualification', host=host, qualified=True,
        remote_root=remote_root, runtime_venv=str(Path(remote_python).parent.parent),
        runtime_config_dir=remote_root+'/qualification-config')
    # This deliberately stops only the local monitor. The authorized remote
    # supervisor remains alive and retains its own attempt lock and heartbeat.
    interrupted = False
    try:
        run_remote_keymaker_job(request, (sys.executable, '-m', 'matrix_core.scientific_regression'),
            target=target, poll_seconds=.3, max_wait_seconds=1., persistent_identity=True, runner=runner)
    except RemoteKeymakerError as exc:
        if 'monitor timeout' not in str(exc):
            raise
        interrupted = True
    if not interrupted:
        raise RuntimeError('job finished before the intended monitor-interruption exercise')
    handle = capture_remote_resume_handle(directory/'remote-keymaker.json', request_path=request,
        remote_python=remote_python, snapshot_request=snapshot_request, expected_runtime=runtime,
        module_search_paths=paths, runner=runner)
    atomic_json_write(directory/'resume-handle.json', handle, allow_nan=False)
    return _recover(directory, handle, runner=runner)


def _recover(directory, handle, *, runner):
    request = directory/'request.json'
    metadata = read_json(directory/'remote-keymaker.json')
    checkpoint = directory/'recovery-checkpoint.json'
    saved = read_json(checkpoint) if checkpoint.exists() else {'statuses': [], 'transport_errors': []}
    statuses = saved['statuses']
    deadline = time.monotonic()+90
    while True:
        try:
            state = recover_remote_job(handle, request_path=request, runner=runner)
        except RemoteKeymakerError as exc:
            saved['transport_errors'].append(str(exc))
            atomic_json_write(checkpoint, saved, allow_nan=False)
            if time.monotonic() > deadline:
                raise
            time.sleep(1.)
            continue
        statuses.append(dict(status=state['status'], identity_sha256=state.get('persistent_status', {}).get('identity', {}).get('identity_sha256')))
        atomic_json_write(checkpoint, saved, allow_nan=False)
        if state['status'] in {'finished', 'failed'}:
            break
        if state['status'] not in {'running'} or time.monotonic() > deadline:
            raise RuntimeError('recovery did not reconcile the original supervisor: '+str(state))
        time.sleep(1.)
    recovered = recover_remote_job(handle, request_path=request, destination=directory/'recovered', runner=runner)
    report = read_json(directory/'recovered/result.json')
    checks = dict(monitor_interrupted=metadata['status'] == 'interrupted', persistent_identity=handle['persistent_identity'],
        same_identity=all(s['identity_sha256'] == handle['identity_sha256'] for s in statuses),
        finished=state['status'] == 'finished',
        result_digest=artifact_digest(directory/'recovered/result.json') == state['persistent_status']['completion']['result_sha256'],
        scientific_regression=report['passed'], verified_reuse=report['reuse']['reusable'],
        lock_automatic_gates=len(report['lock_owner_evidence_ids']) == 4, not_resubmitted=not recovered['resubmitted'])
    result = seal(dict(schema='matrix.keymaker.live_recovery_qualification.v1', host=handle['host'],
        remote_root=metadata['remote_root'], job=metadata['job'], runtime=handle['runtime'], statuses=statuses,
        observed_running_after_reattach=any(s['status'] == 'running' for s in statuses),
        transport_errors=saved['transport_errors'],
        checks=checks, passed=all(checks.values()), final_recovery=recovered,
        scientific_report_sha256=report['report_sha256']), 'qualification_sha256')
    atomic_json_write(directory/'qualification.json', result, allow_nan=False)
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', required=True)
    parser.add_argument('--remote-root', required=True)
    parser.add_argument('--remote-python', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true', help='Recover the saved attempt without launching another job')
    args = parser.parse_args(argv)
    return 0 if qualify(args.host, args.remote_root, args.remote_python, args.output, resume=args.resume)['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
