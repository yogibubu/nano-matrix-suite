#!/usr/bin/env python3
"""Build LOCK in a fresh environment, require native extensions and replay a fit."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import venv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root',type=Path,required=True);p.add_argument('--work-directory',type=Path,required=True)
    p.add_argument('--surface',type=Path,required=True);p.add_argument('--request',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--reference-result',type=Path,required=True)
    p.add_argument('--constraints',type=Path)
    a=p.parse_args();a.source_root=a.source_root.resolve();a.work_directory=a.work_directory.resolve()
    a.work_directory.mkdir(parents=True,exist_ok=True)
    environment=a.work_directory/'venv'
    if environment.exists():raise ValueError('verification requires a new virtual environment directory')
    started=time.perf_counter();venv.EnvBuilder(with_pip=True).create(environment)
    python=environment/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    env=os.environ.copy();env.pop('PYTHONPATH',None);env['PYTHONNOUSERSITE']='1';env['OMP_NUM_THREADS']='1';env['OPENBLAS_NUM_THREADS']='1'
    def run(cmd,name):
        with (a.work_directory/(name+'.log')).open('w') as out:
            r=subprocess.run(cmd,cwd=a.work_directory,env=env,stdout=out,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError(f'{name} failed; see {a.work_directory/(name+".log")}')
    packages=[a.source_root.resolve()/'packages'/name for name in ('matrix-core','matrix-numerics','matrix-chem','matrix-rovib')]
    constraint_args=[] if a.constraints is None else ['--constraint',str(a.constraints.resolve())]
    run([str(python),'-I','-m','pip','install','--report',str(a.work_directory/'installation.json'),*constraint_args,*[str(p) for p in packages],'threadpoolctl==3.6.0'],'install')
    probe='''import json,sys
from pathlib import Path
import matrix_core,matrix_numerics,matrix_chem,matrix_rovib
from matrix_chem import _chem_native
from matrix_rovib import _lock_native
mods=[matrix_core,matrix_numerics,matrix_chem,matrix_rovib,_chem_native,_lock_native]
paths={m.__name__:m.__file__ for m in mods}
assert all(Path(p).is_relative_to(Path(sys.prefix)) for p in paths.values()), paths
print(json.dumps(dict(prefix=sys.prefix,modules=paths)))
'''
    r=subprocess.run([str(python),'-I','-c',probe],env=env,cwd=a.work_directory,capture_output=True,text=True,check=True)
    identity=json.loads(r.stdout)
    output=a.work_directory/'restart.json'
    run([str(python),'-I',str(a.source_root.resolve()/'examples/lock/audit_lam_checkpoint.py'),
         '--surface',str(a.surface.resolve()),'--request',str(a.request.resolve()),'--checkpoint',str(a.checkpoint.resolve()),
         '--output',str(output),'--max-nfev','1','--method','trust_region'],'native_restart')
    result=json.loads(output.read_text());reference=json.loads(a.reference_result.read_text())
    assert result['success'] and result['convergence']['converged']
    assert [r['label'] for r in result['comparisons']]==[r['label'] for r in reference['comparisons']]
    difference=max(abs(r['calculated_MHz']-s['calculated_MHz']) for r,s in zip(result['comparisons'],reference['comparisons'],strict=True))*1.e6
    assert difference<.1, difference
    freeze=subprocess.check_output([str(python),'-I','-m','pip','freeze'],env=env,cwd=a.work_directory,text=True)
    (a.work_directory/'installed_requirements.txt').write_text(freeze)
    versions=json.loads(subprocess.check_output([str(python),'-I','-m','pip','list','--format=json'],env=env,cwd=a.work_directory,text=True))
    (a.work_directory/'environment_constraints.txt').write_text(''.join(r['name']+'=='+r['version']+'\n' for r in versions if not r['name'].startswith('matrix-')))
    report=dict(schema='matrix.lock.clean_install_verification.v1',host=platform.node(),platform=platform.platform(),python=sys.version,
        compiled_extensions_loaded=True,isolated_module_paths=identity,maximum_frequency_difference_Hz=difference,
        status=result['status'],wall_seconds=time.perf_counter()-started,
        inputs={k:dict(path=str(getattr(a,k)),sha256=hashlib.sha256(getattr(a,k).read_bytes()).hexdigest()) for k in ('surface','request','checkpoint','reference_result')},
        installation_report=str(a.work_directory/'installation.json'),requirements=str(a.work_directory/'installed_requirements.txt'))
    (a.work_directory/'qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
