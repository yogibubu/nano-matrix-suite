"""Acquire the frozen four-point S2 TDA path with resident Gaussian tools.

The path projects the relaxed nonplanar TDA geometry onto its heavy-atom
best-fit plane. The planar point is not assumed to be a stationary saddle.
This driver never adds QM points or launches a nuclear grid calculation.
"""
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket

import numpy as np
from matrix_core import CalculationResources, CalculationLaunchAuthorization, build_calculation_launch_plan
from matrix_dvr.analytic_fit_policy import validate_sample_plan, POLICY_ID
from matrix_gaussian.jobs import run_gaussian_job, formchk_checkpoint
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data

ROUTE = '#p B3LYP/6-31+G(d) TDA=(Singlets,Root=2) Freq'
ROOT = Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    request = json.loads((ROOT/'request.json').read_text())
    if (request['status'] != 'approved' or request['route'] != ROUTE
            or request['additional_electronic_points'] != 4
            or request['memory_gb'] != 128 or request['threads'] != 32):
        raise ValueError('Exact authorized four-point TDA plan required')
    validate_sample_plan(sample_count=5, sample_budget=5)
    source = Path(request['source'])
    if digest(source) != request['source_sha256']:
        raise ValueError('TDA reference changed')
    parent = read_gaussian_vibronic_data(source)
    if len(request['jobs']) != 4 or len({row['name'] for row in request['jobs']}) != 4:
        raise ValueError('Four unique frozen points required')
    gdv = Path('/home/enzo/gaussian_versions/gdv.j32/gdv')
    paths = ':'.join(str(gdv/p) for p in ('bsd', 'local', 'extras', '.'))
    resources = CalculationResources(1, 32, 128)
    summaries = []
    for row in request['jobs']:
        directory = ROOT/row['name']
        input_file = directory/'gauin.gjf'
        if digest(input_file) != row['input_sha256']:
            raise ValueError('Frozen input changed')
        if next(line for line in input_file.read_text().splitlines() if line.startswith('#')) != ROUTE:
            raise ValueError('Unapproved route')
        record = directory/'execution.json'
        if record.exists():
            previous = json.loads(record.read_text())
            if previous['status'] != 'completed':
                raise RuntimeError('Preserve and inspect unfinished execution before resuming')
        else:
            plan = build_calculation_launch_plan(backend='Gaussian', input_path=input_file,
                command=[str(gdv/'gdv'), str(input_file)], resources=resources, workdir=directory)
            now = datetime.now(timezone.utc).isoformat()
            authorization = CalculationLaunchAuthorization(plan.sha256, request['user_request'], now)
            (directory/'launch-plan.json').write_text(json.dumps(plan.to_dict(), indent=2)+'\n')
            (directory/'launch-authorization.json').write_text(json.dumps(authorization.to_dict(), indent=2)+'\n')
            metadata = dict(status='running', host=socket.getfqdn(), started_utc=now,
                route=ROUTE, memory_gb=128, threads=32, input_sha256=row['input_sha256'])
            record.write_text(json.dumps(metadata, indent=2)+'\n')
            scratch = directory/'scratch'
            scratch.mkdir(exist_ok=True)
            environment = dict(GAUSS_EXEDIR=paths, GAUSS_SCRDIR=str(scratch), GDVBASIS=str(gdv/'basis'),
                LD_LIBRARY_PATH=paths+':'+os.environ.get('LD_LIBRARY_PATH', ''), PATH=paths+':'+os.environ['PATH'])
            try:
                result = run_gaussian_job(directory, input_path=input_file, executable=str(gdv/'gdv'),
                    resources=resources, launch_authorization=authorization, env=environment)
                text = (directory/'gauin.log').read_text(errors='replace')
                success = (result.exit_code == 0 and
                    text.rfind('Normal termination of Gaussian') > text.rfind('Error termination'))
                metadata.update(status='completed' if success else 'failed', native_log_verified=success,
                    result={k: str(v) if isinstance(v, Path) else v for k, v in asdict(result).items()})
                if success:
                    formchk_checkpoint(directory/'point.chk', executable=str(gdv/'formchk'))
                    if not (directory/'point.fchk').exists():
                        raise RuntimeError('Completed electronic point lacks formatted checkpoint')
            except Exception as error:
                metadata.update(status='failed', error=repr(error))
            metadata['finished_utc'] = datetime.now(timezone.utc).isoformat()
            record.write_text(json.dumps(metadata, indent=2)+'\n')
            if metadata['status'] != 'completed':
                raise RuntimeError('Point failed; remaining frozen points not launched')
        data = read_gaussian_vibronic_data(directory/'point.fchk')
        electronic = data['electronic']
        if electronic is None or electronic['target_state'] != 2:
            raise ValueError('S2 electronic identity missing')
        for key in ('coordinates_bohr', 'gradient_hartree_per_bohr', 'hessian_hartree_per_bohr2'):
            if not np.all(np.isfinite(data[key])):
                raise ValueError('Nonfinite electronic observation')
        e = electronic['states'][:, 0]
        summary = dict(name=row['name'], t=row['t'], energy_hartree=data['energy_hartree'],
            relative_to_minimum_cm=float((data['energy_hartree']-parent['energy_hartree'])*219474.6313705),
            fchk_sha256=digest(directory/'point.fchk'), log_sha256=digest(directory/'gauin.log'),
            target_state=electronic['target_state'], state_energies_hartree=e.tolist(),
            transition_dipole_au=electronic['transition_dipole_au'].tolist())
        (directory/'analysis.json').write_text(json.dumps(summary, indent=2)+'\n')
        summaries.append(summary)
        (ROOT/'progress.json').write_text(json.dumps(dict(completed=len(summaries), total=4,
            points=summaries, protocol_id=POLICY_ID), indent=2)+'\n')
        print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
