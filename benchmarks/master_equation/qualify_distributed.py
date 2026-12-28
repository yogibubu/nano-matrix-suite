"""Real MPI ranks: deterministic rows, bounded CPUs, restart and error unwind."""
from pathlib import Path
import copy,hashlib,json,os,subprocess,sys,time


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':
        raise SystemExit('verified Mac Studio required')
    root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'packages/matrix-kinetics/src'))
    from matrix_kinetics.master_equation import run_request
    import mpi4py
    from mpi4py import MPI
    folder=root/'qualification/distributed';folder.mkdir(exist_ok=True)
    request=dict(schema='matrix.kinetics.master_equation.network_request.v1',mode='numerical_diagnostic',
        energy_reference='zero',temperatures_K=[200,300,400,600],pressures_Pa=[0,10],
        wells=[dict(well='A',energy_cm=[50,150],width_cm=[100,100],log_counts=[0,1],included_sectors=['SAM'])],
        product_channels=[dict(well='A',name='P',rates_s1=[2,4])],
        thermal_pairs=[dict(well='A',first_indices=[0],second_indices=[1],rates_s1=[20])],
        preparation=dict(population=[0,1]),analysis=dict(kind='time_evolution',times_s=[0,.1,1]),
        execution=dict(workers=1,cpu_budget=8,threads_per_worker=1,checkpoint_directory=str(folder/'checkpoint')))
    serial=copy.deepcopy(request);serial['execution'].pop('checkpoint_directory')
    expected=run_request(serial)['rows']
    checkpoint=folder/f'checkpoint_{time.time_ns()}'
    request['execution']['checkpoint_directory']=str(checkpoint)
    initial=None
    path=folder/'request.json';path.write_text(json.dumps(request))
    environment=os.environ.copy()
    launcher='/opt/homebrew/Caskroom/miniforge/base/envs/orca-mpi/bin/mpiexec'
    records=[]
    for ranks in (2,4):
        output=folder/f'result_{ranks}.json';start=time.perf_counter()
        with (folder/f'mpi_{ranks}.log').open('w') as stream:
            subprocess.run([launcher,'-n',str(ranks),sys.executable,'-m','matrix_kinetics.master_equation',str(path),str(output),'--mpi'],
                env=environment,cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=60)
        actual=json.loads(output.read_text())
        if actual['rows']!=expected:raise AssertionError('MPI rows differ from serial')
        current={p.name:p.stat().st_mtime_ns for p in checkpoint.glob('*.json')}
        if initial is None:
            if len(current)!=len(expected):raise AssertionError('MPI did not persist every completed condition')
            initial=current
        if current!=initial:raise AssertionError('restart rewrote or recalculated completed conditions')
        records.append(dict(ranks=ranks,rows=len(expected),rows_identical=True,
                            checkpoints_unchanged=ranks!=2,cold_computation=ranks==2,complete_wall_s=time.perf_counter()-start,
                            execution=actual['execution']))
    # Exactly one rank receives the invalid temperature; all must unwind.
    request['temperatures_K']=[200,-1];request['pressures_Pa']=[0]
    path.write_text(json.dumps(request))
    with (folder/'mpi_failure.log').open('w') as stream:
        result=subprocess.run([launcher,'-n','2',sys.executable,'-m','matrix_kinetics.master_equation',str(path),str(folder/'invalid.json'),'--mpi'],
            env=environment,cwd=root,stdout=stream,stderr=subprocess.STDOUT,timeout=60)
    if not result.returncode or (folder/'invalid.json').exists():raise AssertionError('invalid rank did not fail transaction')
    report=dict(rows=records,failed_rank_unwound=True,mpi4py=mpi4py.__version__,mpi=MPI.Get_library_version(),
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'packages/matrix-kinetics/src/matrix_kinetics/master_equation').glob('*.py')},
        scope='Real two/four MPI ranks on one verified Mac Studio host; multi-host transport remains a separate deployment check. CPU budget is per host; complete E,J solves remain within ranks.')
    (root/'qualification/distributed.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(records),flush=True)


if __name__=='__main__':main()
