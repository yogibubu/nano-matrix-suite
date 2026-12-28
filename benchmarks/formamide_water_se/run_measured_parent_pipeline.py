"""Checkpoint-preserving remote nuclear pilot from one frozen electronic fit.

This orchestration has no electronic callback. Geometry/mass caches, nuclear
states and local rotational observables remain separate, hash-bound stages.
"""
from pathlib import Path
from datetime import datetime,timezone
import fcntl,hashlib,json,os,subprocess,sys,time


def main():
    root=Path(os.environ['IA_CAMPAIGN_ROOT']);label=os.environ.get('IA_PIPELINE_LABEL','pilot')
    if not label.replace('_','').replace('-','').isalnum():raise ValueError('Simple pipeline label required')
    config_file=label+'_config.json';config=json.loads((root/config_file).read_text())
    if os.uname().nodename!=config['allowed_host']:
        raise RuntimeError('Nuclear pilot host identity differs')
    lock=(root/(label+'.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    env=dict(os.environ,**config['environment']);python=Path(sys.executable)
    files=[config_file,'run_odd_bath_parent.py','precompute_odd_metric_chunks.py',
        'precompute_isotope_observables.py','integrate_variable_fast_rotation.py','assemble_eckart_hybrid.py',
        env['IA_ODD_MODEL'],env['IA_ODD_MINIMUM_SURFACE']]
    request=dict(source_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files},
        nuclear_pilot=True,new_QM=0,final_DeltaVib_ready=False)
    if (root/(label+'_request.json')).exists() and json.loads((root/(label+'_request.json')).read_text())!=request:
        raise ValueError('Frozen nuclear pilot source changed')
    (root/(label+'_request.json')).write_text(json.dumps(request,indent=2)+'\n')
    def state(stage,**details):
        payload=dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
            host=os.uname().nodename,new_QM=0,final_DeltaVib_ready=False,**details)
        temp=root/(label+'_status.tmp');temp.write_text(json.dumps(payload,indent=2)+'\n');temp.replace(root/(label+'_status.json'))
        print(json.dumps(payload),flush=True)
    def launch(name):
        stream=(root/(label+'_'+name+'.log')).open('a')
        p=subprocess.Popen([str(python),str(root/(name+'.py'))],cwd=root,env=env,
            stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        stream.close();return p
    folder=root/env['IA_ODD_OUTPUT']/config['case']
    try:
        cutoff=max(int(v) for v in env['IA_ODD_CUTOFFS'].split(','))
        completed_files=[folder/'fields.npz',folder/f'Q{cutoff}_states.npz',folder/f'Q{cutoff}_result.json',folder/'results.json']
        if all(p.exists() for p in completed_files):
            state('reusing_completed_nuclear_checkpoint',cutoff=cutoff)
        else:
            nuclear=launch('run_odd_bath_parent');state('building_nuclear_fields',solver_pid=nuclear.pid)
            first=folder/'chunks/000000.npz';deadline=time.monotonic()+1800
            while not first.exists() and nuclear.poll() is None:
                if time.monotonic()>deadline:raise RuntimeError('No first checkpoint within pilot preparation window')
                time.sleep(2)
            if nuclear.poll() not in (None,0):raise RuntimeError('Nuclear driver failed before its first field checkpoint')
            helper=None
            if not (folder/'fields.npz').exists():
                helper=launch('precompute_odd_metric_chunks');state('parallel_nuclear_fields',solver_pid=nuclear.pid,helper_pid=helper.pid)
            code=nuclear.wait()
            if helper is not None and helper.wait()!=0:raise RuntimeError('Parallel nuclear cache failed; completed chunks preserved')
            if code:raise RuntimeError('Nuclear pilot failed; completed caches and states preserved')
        state('contracting_local_rotational_observables')
        cache=env.get('IA_OBSERVABLE_CACHE_NAME',env['IA_OBSERVABLE_GRID'])
        isotope=env.get('IA_ODD_ISOTOPE','parent')
        cached=root/'eckart_physical_mean_bath/observable_fields'/cache/isotope
        if not ((cached/'fields.npz').exists() and (cached/'audit.json').exists()):
            if launch('precompute_isotope_observables').wait():raise RuntimeError('Local rotational observable contraction failed')
        else:state('reusing_completed_rotational_observables',isotopologue=isotope)
        state('assembling_parent_DeltaVib')
        if launch('assemble_eckart_hybrid').wait():raise RuntimeError('Parent hybrid contraction failed')
        state('parent_pilot_complete',result=str(folder/'hybrid_full_observables.json'))
    except Exception as exc:
        state('pilot_failed',error=str(exc));raise


if __name__=='__main__':main()
