"""Continue an existing sparse checkpoint; independently verify each stage."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('case', 'model', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--target', type=float, required=True)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    if not 0 < a.target < 1:
        p.error('target must be between zero and one')
    scripts = Path(__file__).resolve().parent
    session = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    archive = a.output.parent/'continuation_005'/session
    archive.mkdir(parents=True)
    fixed = [a.case/'field.npz', a.case/'dipole.npz', a.model/'reference.npz', a.model/'preparation.npz']
    protected = {str(x): hashlib.sha256(x.read_bytes()).hexdigest() for x in fixed+list(a.output.glob('source_*.npz'))}
    def check():
        for path, digest in protected.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
                raise ValueError('Changed protected input or rate column: '+path)
    def status(**value):
        tmp = archive/'status.pending.json'
        tmp.write_text(json.dumps(dict(driver_pid=os.getpid(), target=a.target,
            updated_utc=datetime.now(timezone.utc).isoformat(), **value), indent=2)+'\n')
        tmp.replace(archive/'status.json')
    common = ['--case', str(a.case), '--model', str(a.model), '--output', str(a.output)]
    status(phase='verifying-original-checkpoint')
    with (archive/'verify_original.log').open('w') as log:
        subprocess.run([sys.executable, str(scripts/'verify_sparse_cascade.py'), *common],
            stdout=log, stderr=subprocess.STDOUT, check=True)
    for stage in range(10000):
        check()
        status(phase='acquiring', stage=stage)
        with (archive/f'acquire_{stage:04d}.log').open('w') as log:
            subprocess.run([sys.executable, str(scripts/'run_sparse_cascade.py'), *common,
                '--workers', str(a.workers), '--maximum-seconds', '900',
                '--maximum-new-pairs', '150000', '--target', str(a.target)],
                stdout=log, stderr=subprocess.STDOUT, check=True)
        with (archive/f'verify_{stage:04d}.log').open('w') as log:
            subprocess.run([sys.executable, str(scripts/'verify_sparse_cascade.py'), *common],
                stdout=log, stderr=subprocess.STDOUT, check=True)
        check()
        v = json.loads((a.output/'verification.json').read_text())
        snap = archive/f'stage_{stage:04d}'
        snap.mkdir()
        for name in ('report.json','verification.json','cascade.npz','spectrum.npz'):
            shutil.copy2(a.output/name, snap/name)
        protected.update({str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in a.output.glob('source_*.npz')})
        (snap/'protected_sha256.json').write_text(json.dumps(protected, indent=2)+'\n')
        done = max(v['unresolved_probability']) < a.target
        status(phase='converged' if done else 'verified-checkpoint', stage=stage,
            sources=v['verified_sources'], unresolved_probability=v['unresolved_probability'])
        if done:
            return

if __name__ == '__main__':
    main()
