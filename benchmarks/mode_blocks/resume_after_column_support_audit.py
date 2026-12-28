"""Close a saved source's external support in complete batches, then resume."""
import argparse
import fcntl
import json
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic

import numpy as np
from requalify_cascade import atomic, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('case', 'model', 'cascade', 'output', 'runtime', 'initial-audit'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--source', type=int, required=True)
    p.add_argument('--workers', type=int, default=64)
    p.add_argument('--compute-host', required=True)
    p.add_argument('--maximum-rounds', type=int, default=4)
    p.add_argument('--maximum-states', type=int, default=50000)
    p.add_argument('--maximum-polyad', type=int, default=10000)
    p.add_argument('--maximum-harmonic-energy-cm', type=float, default=4600.)
    p.add_argument('--maximum-new-pairs', type=int, default=150000)
    p.add_argument('--maximum-stages', type=int, default=16)
    p.add_argument('--target', type=float, default=.005)
    a = p.parse_args()
    if socket.gethostname() != a.compute_host or a.compute_host != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    if (min(a.workers, a.maximum_states, a.maximum_polyad, a.maximum_stages,
            a.maximum_new_pairs) < 1 or a.maximum_rounds < 0 or
            not 0 < a.target < 1 or not 0 < a.maximum_harmonic_energy_cm < np.inf):
        raise ValueError('Invalid closure or acquisition resource limit')
    a.output.mkdir(parents=True, exist_ok=True)
    owner = (a.output/'owner.lock').open('a')
    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
    start = monotonic()
    def status(phase, **extra):
        row = dict(phase=phase, source=a.source, elapsed_s=monotonic()-start, **extra)
        atomic(a.output/'status.json', row)
        print(json.dumps(row), flush=True)

    def run(path, log, *args):
        common = ['--case', a.case, '--compute-host', a.compute_host, '--workers', a.workers]
        with log.open('a') as stream:
            proc = subprocess.run([sys.executable, str(path), *map(str, [*common, *args])],
                                  stdout=stream, stderr=subprocess.STDOUT)
        if proc.returncode:
            status('stage-stopped-checkpoints-preserved', stage=path.stem,
                   exit_code=proc.returncode, log=str(log))
            raise SystemExit(proc.returncode)

    receipt = json.loads((a.cascade/'saved_order_audit/verification.json').read_text())
    with np.load(a.model/'reference.npz') as ref:
        if not receipt['verified'] or receipt['reference_identity'] != str(ref['identity']):
            raise ValueError('Original checkpoint audit does not match the source model')
    model = a.model
    audit = a.initial_audit
    audit_script = Path(__file__).with_name('audit_column_resonant_support.py')
    for step in range(a.maximum_rounds+1):
        d = a.output/f'round_{step:03d}'
        d.mkdir(exist_ok=True)
        if step:
            audit = d/'audit'
            status('auditing-entire-expanded-column', round=step, model=str(model))
            run(audit_script, d/'audit.log', '--model', model, '--source', a.source,
                '--output', audit)
        report = json.loads((audit/'audit.json').read_text())
        inputs = json.loads((audit/'inputs.json').read_text())
        if any(sha(Path(path)) != digest for path, digest in inputs['files'].items()):
            raise ValueError('Input of completed column audit changed')
        requests = audit/'required_support.json'
        pairs = json.loads(requests.read_text())['pairs']
        with np.load(model/'reference.npz') as ref:
            if (not report['complete'] or report['source'] != a.source or
                    report['reference_identity'] != str(ref['identity']) or
                    report['requests'] != len(pairs)):
                raise ValueError('Completed audit does not describe this source and model')
            if pairs:
                maximum = float(np.max(np.asarray(pairs)@ref['frequencies_cm']))
        if not pairs:
            break
        if step == a.maximum_rounds or maximum > a.maximum_harmonic_energy_cm:
            status('column-support-resource-limit', round=step, requests=len(pairs),
                   maximum_required_energy_cm=maximum, audit=str(audit), model=str(model))
            raise SystemExit(2)
        status('extending-all-column-partners', round=step, requests=len(pairs),
               maximum_required_energy_cm=maximum, audit=str(audit), model=str(model))
        run(a.runtime/'extend_resonant_support.py', d/'extension.log', '--model', model,
            '--requests', requests, '--output', d/'extension',
            '--maximum-states', a.maximum_states, '--maximum-polyad', a.maximum_polyad,
            '--maximum-harmonic-energy-cm', a.maximum_harmonic_energy_cm)
        model = d/'extension/model'
        with (d/'mask.log').open('a') as stream:
            subprocess.run([sys.executable, str(a.runtime/'property_reference_mask.py'),
                            '--model', str(model), '--compute-host', a.compute_host],
                           check=True, stdout=stream, stderr=subprocess.STDOUT)
    # Do not migrate the expensive journal until the new column supports have
    # been checked. All intermediate references and original data are kept.
    moments = a.output/'moments'
    status('column-support-checked-migrating-original-journal', model=str(model), audit=str(audit))
    run(a.runtime/'refresh_supported_reference.py', a.output/'moments.log',
        '--old-model', a.model, '--new-model', model, '--archive', a.cascade, '--output', moments)
    status('resuming-guarded-cascade', model=str(model), audit=str(audit))
    run(a.runtime/'continue_supported_cascade.py', a.output/'cascade.log',
        '--old-model', a.model, '--model', model, '--archive', a.cascade, '--moments', moments,
        '--output', a.output/'cascade', '--target', a.target, '--maximum-stages', a.maximum_stages,
        '--maximum-new-pairs', a.maximum_new_pairs)
    finished = json.loads((a.output/'cascade/status.json').read_text())
    if not finished.get('cascade_probabilities_qualified'):
        raise ValueError('Missing cascade probability qualification')
    status('finite-reference-cascade-verified', model=str(model), audit=str(audit))


if __name__ == '__main__':
    main()
