"""Detached, finite IRC handoff after certified entrance TS1 recovery."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,fcntl,json,os,socket,subprocess,time
from recover_oh_c2h4_ts1 import GDV,parse,save


def run(root):
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('verified Oracle required')
    root=root.resolve()
    with (root/'irc_handoff.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        target=root/'TS1_qualification.json';deadline=time.monotonic()+24*3600
        while not target.exists():
            if time.monotonic()>deadline:raise TimeoutError('finite TS1 waiting interval exhausted')
            log=(root/'campaign.log').read_text(errors='replace') if (root/'campaign.log').exists() else ''
            if 'Traceback (most recent call last)' in log:raise RuntimeError('stationary recovery stopped; preserve its checkpoints')
            time.sleep(30)
        qualified=json.loads(target.read_text())
        if not qualified['entrance_TS1_qualified']:raise ValueError('entrance TS1 identity gate failed')
        plan=dict(source_TS1_log_sha256=qualified['sha256'],branches=['Forward','Reverse'],
            max_points_per_branch=24,step_bohr_sqrt_amu=.1,maximum_corrector_cycles=30,
            cores_per_job=8,max_concurrent_jobs=2,new_DVR_configurations=0,
            method='revDSD-PBEP86-D3(BJ)/jun-cc-pVTZ',initial_hessian='read-only qualified TS1 checkpoint')
        output=root/'IRC';output.mkdir(exist_ok=True)
        if (output/'plan.json').exists() and json.loads((output/'plan.json').read_text())!=plan:raise ValueError('IRC source plan changed')
        save(output/'plan.json',plan)
        def branch(direction):
            folder=output/direction;folder.mkdir(exist_ok=True);log=folder/'irc.log'
            if log.exists() and 'Normal termination of Gaussian' in log.read_text(errors='replace'):return parse(log)
            if (folder/'irc.gjf').exists():raise RuntimeError('unfinished IRC checkpoint retained: '+direction)
            text=(f'%oldchk={root}/TS1/job.chk\n%chk=irc.chk\n%mem=12GB\n%nprocshared=8\n'
                '#p revDSDPBEP86D3/ChkBasis NoSymm Density=Current SCF=(XQC,Conver=10,MaxCycle=256) Integral=SuperFineGrid Geom=AllCheck Guess=Read '
                f'IRC=(RCFC,{direction},LQA,MaxPoints=24,StepSize=10,MaxCycle=30)\n\n')
            (folder/'irc.gjf').write_text(text);scratch=folder/'scratch';scratch.mkdir(exist_ok=True)
            env=dict(os.environ,GAUSS_SCRDIR=str(scratch),OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1')
            print('IRC START',direction,flush=True)
            with (folder/'launcher.log').open('a') as stream:completed=subprocess.run([str(GDV),'irc.gjf','irc.log'],cwd=folder,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=21600)
            if completed.returncode or not log.exists() or 'Normal termination of Gaussian' not in log.read_text(errors='replace'):raise RuntimeError('IRC incomplete; checkpoint preserved: '+direction)
            result=parse(log);save(folder/'status.json',result);print('IRC DONE',direction,flush=True);return result
        with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(branch,plan['branches']))
        save(output/'results.json',dict(plan=plan,branches=results,
            full_asymptotic_connectivity_qualified=False,scope='finite local IRC for subsequent branch/basin audit; not yet a complete SCT tunneling path'))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);run(parser.parse_args().root)
