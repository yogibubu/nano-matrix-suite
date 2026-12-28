"""Launch the explicitly requested S1 TDA anharmonic job using general owners."""
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
from matrix_core import CalculationResources, CalculationLaunchAuthorization, build_calculation_launch_plan
from matrix_gaussian.jobs import run_gaussian_job, formchk_checkpoint


def main():
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('verified Oracle required')
    directory = Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S1_TDA_B3LYP_anharm_20261027')
    request = json.loads((directory/'request.json').read_text())
    input_file = directory/request['input_file']; record = directory/'execution.json'
    if record.exists():
        print('Existing execution preserved:', record); return
    route = '#p B3LYP/6-31+G(d) TDA=(Singlets,Root=1) Opt Freq=Anharmonic'
    if (request['status'] != 'approved' or request['route'] != route
            or hashlib.sha256(input_file.read_bytes()).hexdigest() != request['input_sha256']):
        raise ValueError('exact requested input required')
    resources = CalculationResources(1, 32, 128)
    gdv = Path('/home/enzo/gaussian_versions/gdv.j32/gdv'); executable = str(gdv/'gdv')
    plan = build_calculation_launch_plan(backend='Gaussian', input_path=input_file,
        command=[executable, str(input_file)], resources=resources, workdir=directory)
    now = datetime.now(timezone.utc).isoformat()
    authorization = CalculationLaunchAuthorization(plan.sha256, request['user_request'], now)
    (directory/'launch-plan.json').write_text(json.dumps(plan.to_dict(), indent=2)+'\n')
    (directory/'launch-authorization.json').write_text(json.dumps(authorization.to_dict(), indent=2)+'\n')
    metadata = dict(status='running', host=socket.getfqdn(), started_utc=now, pid=os.getpid(), route=route)
    record.write_text(json.dumps(metadata, indent=2)+'\n')
    paths = ':'.join(str(gdv/p) for p in ('bsd', 'local', 'extras', '.'))
    scratch = directory/'scratch'; scratch.mkdir(exist_ok=True)
    environment = dict(GAUSS_EXEDIR=paths, GAUSS_SCRDIR=str(scratch), GDVBASIS=str(gdv/'basis'),
        LD_LIBRARY_PATH=paths+':'+os.environ.get('LD_LIBRARY_PATH', ''), PATH=paths+':'+os.environ['PATH'])
    try:
        result = run_gaussian_job(directory, input_path=input_file, executable=executable,
            resources=resources, launch_authorization=authorization, env=environment)
        text = input_file.with_suffix('.log').read_text(errors='replace')
        success = result.exit_code == 0 and text.rfind('Normal termination of Gaussian') > text.rfind('Error termination')
        metadata.update(status='completed' if success else 'failed', native_log_verified=success,
            result={k: str(v) if isinstance(v, Path) else v for k, v in asdict(result).items()})
        if success:
            formchk_checkpoint(directory/'4pyrone_S1_TDA_B3LYP_anharm.chk', executable=str(gdv/'formchk'))
    except Exception as error:
        metadata.update(status='failed', error=repr(error))
    metadata['finished_utc'] = datetime.now(timezone.utc).isoformat()
    record.write_text(json.dumps(metadata, indent=2)+'\n')


if __name__ == '__main__':
    main()
