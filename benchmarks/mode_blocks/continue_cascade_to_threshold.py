"""Resume a fixed molecular cascade through verified acquisition checkpoints.

This driver changes acquisition coverage only. Every completed stage is replayed
before another starts; fixed inputs and previous rate columns are immutable.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np


def fingerprint(paths):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def require_unchanged(expected):
    for name, digest in expected.items():
        p = Path(name)
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Immutable cascade input or old source changed: {p}')


def target_met(residual, target):
    q = np.asarray(residual, float)
    if q.shape != (2,) or not np.all(np.isfinite(q)) or np.any(q < 0):
        raise ValueError('Two finite nonnegative first-hit residuals required')
    return bool(np.max(q) <= target)


def write_status(path, **fields):
    payload = dict(updated_utc=datetime.now(timezone.utc).isoformat(), **fields)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'reference-export', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--target-residual', type=float, default=.001)
    p.add_argument('--new-pairs-per-stage', type=int, default=150000)
    p.add_argument('--seconds-per-stage', type=float, default=1800.)
    p.add_argument('--wait-pid', type=int)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--priority', choices=('frontier-per-new-pair', 'limiting-model-per-new-pair'),
                   default='limiting-model-per-new-pair')
    a = p.parse_args()
    if not 0 < a.target_residual < 1 or a.new_pairs_per_stage < 1 or a.seconds_per_stage <= 0 or a.workers < 1:
        p.error('Positive stage budgets and a target between zero and one required')
    a.inputs = a.inputs.resolve(); a.reference_export = a.reference_export.resolve()
    a.output = a.output.resolve()
    scripts = Path(__file__).resolve().parent
    runner = scripts / 'extend_cached_cascade.py'
    verifier = scripts / 'summarize_cascade_extension.py'
    status = a.output / 'production_status.json'
    stages = a.output / 'verified_stages'; stages.mkdir(exist_ok=True)
    logs = a.output / 'production_logs'; logs.mkdir(exist_ok=True)
    session = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    fixed = fingerprint([a.inputs / n for n in ('reference.npz', 'acquired_rates.npz',
        'bare_properties.npz', 'inputs/field.npz', 'inputs/dipole.npz')]
        + [a.reference_export, runner, verifier, Path(__file__).resolve()])
    initial_report = json.loads((a.output / 'report.json').read_text())
    protected = fingerprint([a.output / f'source_{source:06d}' / 'resolved_source.npz'
                             for source in initial_report['added_sources']])
    pair_budget = a.new_pairs_per_stage
    with np.load(a.inputs / 'reference.npz') as reference:
        state_count = len(reference['states'])
    maximum_pairs = state_count * (state_count + 1) // 2
    common = ['--inputs', str(a.inputs), '--reference-export', str(a.reference_export)]
    current = None
    try:
        if a.wait_pid:
            write_status(status, phase='waiting-for-current-acquisition', driver_pid=os.getpid(),
                         acquisition_pid=a.wait_pid, target_residual=a.target_residual)
            while True:
                try:
                    os.kill(a.wait_pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(5.)
        iteration = 0
        while True:
            require_unchanged(fixed); require_unchanged(protected)
            run = json.loads((a.output / 'report.json').read_text())
            source_count = run['final_sources']
            write_status(status, phase='verifying', driver_pid=os.getpid(),
                         source_columns=source_count, target_residual=a.target_residual)
            with (logs / f'verify_{source_count:06d}_{session}_{iteration:03d}.log').open('w') as stream:
                subprocess.run([sys.executable, str(verifier), *common, '--extension', str(a.output)],
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
            verified = json.loads((a.output / 'verification.json').read_text())
            if verified['final_sources'] != source_count or not verified['all_new_source_columns_verified']:
                raise ValueError('Acquisition and independently verified source inventories differ')
            q = verified['new_residual']
            require_unchanged(fixed); require_unchanged(protected)
            protected = fingerprint(sorted(a.output.glob('source_*/resolved_source.npz')))
            snapshot = stages / f'sources_{source_count:06d}_{session}_{iteration:03d}'
            snapshot.mkdir(exist_ok=False)
            for name in ('report.json', 'verification.json', 'cascade.npz', 'comparison.npz'):
                shutil.copy2(a.output / name, snapshot / name)
            (snapshot / 'provenance.json').write_text(json.dumps(dict(fixed_inputs=fixed,
                protected_source_columns=protected, target_residual=a.target_residual), indent=2) + '\n')
            if target_met(q, a.target_residual):
                write_status(status, phase='converged', driver_pid=os.getpid(),
                    source_columns=source_count, unresolved_probability=q,
                    verified_downward_transitions=verified['verified_transitions'],
                    target_residual=a.target_residual, checkpoint=str(snapshot), new_electronic_jobs=0)
                return
            write_status(status, phase='acquiring', driver_pid=os.getpid(),
                source_columns=source_count, unresolved_probability=q,
                target_residual=a.target_residual, new_pairs_budget=pair_budget,
                seconds_budget=a.seconds_per_stage, verified_checkpoint=str(snapshot))
            command = [sys.executable, '-u', str(runner), *common, '--output', str(a.output),
                '--native', '--workers', str(a.workers), '--priority', a.priority, '--target-residual', str(a.target_residual),
                '--maximum-new-sources', str(state_count), '--maximum-new-bare-pairs', str(pair_budget),
                '--maximum-seconds', str(a.seconds_per_stage)]
            log_path = logs / f'acquire_after_{source_count:06d}_{session}_{iteration:03d}.log'
            with log_path.open('w') as stream:
                current = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
                write_status(status, phase='acquiring', driver_pid=os.getpid(),
                    acquisition_pid=current.pid, source_columns=source_count, unresolved_probability=q,
                    target_residual=a.target_residual, new_pairs_budget=pair_budget,
                    seconds_budget=a.seconds_per_stage, log=str(log_path), verified_checkpoint=str(snapshot))
                code = current.wait(); current = None
            if code:
                raise RuntimeError(f'Native acquisition failed with exit code {code}; see {log_path}')
            after = json.loads((a.output / 'report.json').read_text())
            if after['final_sources'] <= source_count:
                if pair_budget >= maximum_pairs:
                    raise RuntimeError('No complete-column progress within the full finite pair inventory')
                pair_budget = min(2 * pair_budget, maximum_pairs)
            iteration += 1
    except BaseException as exc:
        if current is not None and current.poll() is None:
            current.terminate(); current.wait()
        write_status(status, phase='failed', driver_pid=os.getpid(), error=str(exc),
                     target_residual=a.target_residual)
        raise


if __name__ == '__main__':
    main()
