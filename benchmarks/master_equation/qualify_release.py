"""Run nonoverlapping final qualification stages only on verified Mac Studio."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,time


def main():
    name=subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()
    if name!='Mac Studio di Vincenzo':raise SystemExit('verified Mac Studio required')
    root=Path(__file__).resolve().parents[2];folder=root/'qualification'
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');history=folder/'history'/stamp
    history.mkdir(parents=True,exist_ok=False)
    for path in folder.glob('*.json'):shutil.copy2(path,history/path.name)
    environment=os.environ.copy();environment.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        PYTHONPATH=os.pathsep.join(str(root/('packages/'+p+'/src')) for p in ('matrix-kinetics','matrix-rovib','matrix-trinity')))
    def snapshot():
        return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'packages/matrix-kinetics/src/matrix_kinetics/master_equation').glob('*.py')}
    frozen=snapshot()
    records=[]
    stages=('qualify_core','compare_tumme','compare_mess','compare_mess_low_eigenvalue',
            'compare_mess_mixture','compare_mess_recursive','compare_mess_recursive_up',
            'compare_tumme_collision_models','compare_cantera_exports',
            'benchmark_tumme','benchmark_parallel','qualify_scaling','qualify_distributed')
    logs={'qualify_core':'core_release','compare_tumme':'tumme','compare_mess':'mess',
        'compare_mess_low_eigenvalue':'mess_low_eigenvalue','compare_mess_mixture':'mess_mixture',
        'compare_mess_recursive':'mess_recursive','compare_mess_recursive_up':'mess_recursive_up',
        'benchmark_tumme':'performance_tumme','benchmark_parallel':'performance_parallel',
        'qualify_scaling':'scaling','qualify_distributed':'distributed',
        'compare_tumme_collision_models':'tumme_collision_models','compare_cantera_exports':'cantera_exports'}
    for stage in stages:
        if snapshot()!=frozen:raise SystemExit('source changed during qualification; freeze sources before restarting')
        settings=dict(environment)
        if stage=='qualify_distributed':
            settings['MPI4PY_LIBMPI']='/opt/homebrew/Caskroom/miniforge/base/envs/orca-mpi/lib/libmpi.40.dylib'
            settings['PYTHONPATH']=str(root/'reference/mpi4py')+os.pathsep+settings['PYTHONPATH']
        print(json.dumps(dict(stage=stage,status='running')),flush=True);start=time.perf_counter()
        with (folder/(logs[stage]+'.log')).open('w') as stream:
            outcome=subprocess.run([sys.executable,str(Path(__file__).parent/(stage+'.py'))],cwd=root,env=settings,
                                   stdout=stream,stderr=subprocess.STDOUT,timeout=900)
        changed=snapshot()!=frozen
        row=dict(stage=stage,exit_code=outcome.returncode,wall_s=time.perf_counter()-start,source_unchanged=not changed)
        records.append(row);print(json.dumps(row),flush=True)
        (folder/'release.json').write_text(json.dumps(dict(host=name,started_utc=stamp,source_sha256=frozen,stages=records),indent=2)+'\n')
        if outcome.returncode or changed:raise SystemExit(outcome.returncode or 1)


if __name__=='__main__':main()
