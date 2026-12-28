"""Resume a frozen-model moment refresh with validated compact property tables.

The old source and all completed target parts remain immutable. Optional handoff
pauses only a predecessor whose case and output match the supplied checkpoint.
"""
import argparse,fcntl,inspect,json,os,signal,socket,sys,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from requalify_cascade import atomic,sha,result_from_reference
from prepare_cascade_case import load_field
from property_reference_mask import prepare_mask
from refresh_property_journal import refresh_property_journal
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty


def suspend_predecessor(pid,case,output,*,proc_root=Path('/proc')):
    """Suspend only the owner of the exact case and checkpoint being resumed."""
    args=(proc_root/str(pid)/'cmdline').read_bytes().decode().split('\0')
    def option(name):return Path(args[args.index(name)+1]).resolve()
    if option('--case')!=case.resolve() or option('--output')!=output.resolve():
        raise ValueError('Predecessor is not the case/output being resumed')
    os.kill(pid,signal.SIGSTOP)
    for _ in range(100):
        if (proc_root/str(pid)/'stat').read_text().split()[2] in ('T','t'):return args
        time.sleep(.01)
    raise RuntimeError('Predecessor did not suspend')


def preserve_completed_parts(source,target):
    """Share atomic completed files; retain interrupted writes at their source."""
    target.mkdir(parents=True,exist_ok=True)
    paths=sorted(q for q in source.glob('part_*.npz') if q.stem[5:].isdigit())
    if not paths:raise ValueError('Completed moment checkpoints are required')
    for path in paths:
        dest=target/path.name
        if dest.exists():
            if sha(dest)!=sha(path):raise ValueError('Completed target checkpoint differs')
        else:os.link(path,dest)
    return len(paths)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('case','model','source-model','archive','resume-journal','reference-validation','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--compute-host',required=True);p.add_argument('--workers',type=int,default=32)
    p.add_argument('--predecessor-pid',type=int);p.add_argument('--continue-cascade',action='store_true')
    p.add_argument('--target',type=float,default=.01);p.add_argument('--maximum-polyad',type=int,default=100000)
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    if a.workers<1 or not 0<a.target<1:raise ValueError('Valid workers and target required')
    a.output.mkdir(parents=True,exist_ok=True);lock=(a.output/'owner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fixed={str(q.resolve()):sha(q) for q in (a.case/'field.npz',a.case/'dipole.npz',a.model/'reference.npz',a.source_model/'reference.npz',a.reference_validation,Path(__file__),Path(inspect.getfile(NativeResonantProperty)))}
    config=dict(files=fixed,workers=a.workers,target=a.target,maximum_polyad=a.maximum_polyad)
    if (a.output/'inputs.json').exists():
        if json.loads((a.output/'inputs.json').read_text())!=config:raise ValueError('Refresh inputs changed')
    else:atomic(a.output/'inputs.json',config)
    started=time.time()
    def progress(row):
        row=dict(row,host=socket.gethostname(),elapsed_s=time.time()-started)
        atomic(a.output/'status.json',row)
        if time.time()-progress.last>=30:print(json.dumps(row),flush=True);progress.last=time.time()
    progress.last=0.
    if not json.loads(a.reference_validation.read_text()).get('verified'):raise ValueError('A validated fixed reference is required')
    prepare_mask(a.model)
    with np.load(a.model/'reference.npz') as ref,np.load(a.source_model/'reference.npz') as source:
        states=ref['states'];identity=str(ref['identity']);source_identity=str(source['identity'])
        np.testing.assert_array_equal(states[:len(source['states'])],source['states'])
        np.testing.assert_array_equal(ref['frequencies_cm'],source['frequencies_cm'])
        field=load_field(a.case)
        with np.load(a.case/'field.npz') as z:
            if 'quartic_coverage' in z:
                from dataclasses import replace
                field=replace(field,quartic_coverage=str(z['quartic_coverage']))
        with np.load(a.case/'dipole.npz') as z:d1,d2,d3=(z[k] for k in ('D1','D2','D3_repeated_model'))
        derivatives=SonicPropertyDerivatives(np.r_[d1,d1],np.r_[d2,np.zeros_like(d2)],np.r_[d3,np.zeros_like(d3)])
        provider=NativeResonantProperty.from_gvpt2(result_from_reference(ref),field,derivatives,modalized=_modalize_sonic_field(field),
            maximum_work=1000000000,moment_cache_bytes=0,field_cache_bytes=128*1024**2,structural_cache_bytes=128*1024**2)
    paths=sorted(q for q in a.resume_journal.glob('part_*.npz') if q.stem[5:].isdigit())
    if not paths:raise ValueError('Completed moment checkpoints are required')
    controls=0
    for path in (paths[0],paths[-1]):
        with np.load(path) as z:
            if str(z['identity'])!=identity:raise ValueError('Completed checkpoint belongs to another model')
            ids=np.unique([0,len(z['pairs'])-1]);pp=z['pairs'][ids];expected=z['orders'][ids]
        np.testing.assert_allclose(provider.moments(states[pp[:,0]],states[pp[:,1]]),expected,atol=2e-10,rtol=2e-10);controls+=len(pp)
    if a.predecessor_pid is not None:
        args=suspend_predecessor(a.predecessor_pid,a.case,a.resume_journal.parent.parent)
        atomic(a.output/'preserved_predecessor.json',dict(pid=a.predecessor_pid,suspended=True,command=args,preflight_controls=controls))
    moments=a.output/'moments';target=moments/'bare_parts'
    preserved=preserve_completed_parts(a.resume_journal,target)
    progress(dict(phase='resuming-completed-reference-moments',preflight_controls=controls,preserved_parts=preserved))
    report=refresh_property_journal(provider,states,a.archive/'bare_parts',target,source_identity,identity,workers=a.workers,progress=progress)
    report.update(phase='saved-orders-qualified-and-updated',cascade_probabilities_qualified=False,preflight_controls=controls)
    for path,digest in fixed.items():
        if sha(Path(path))!=digest:raise ValueError('Input changed during resumed refresh')
    atomic(moments/'refresh_validation.json',report);progress(report)
    if a.continue_cascade:
        model=a.output/'model'
        if not model.exists():os.symlink(a.model.resolve(),model,target_is_directory=True)
        validation=json.loads(a.reference_validation.read_text());validation.update(verified=True,reference_identity=identity,
            scope='Existing internally completed reference; external support remains subject to the full property guard')
        atomic(a.output/'support_validation.json',validation)
        workflow=a.output/'qualification';(workflow/'round_000').mkdir(parents=True,exist_ok=True)
        link=workflow/'round_000/moments'
        if not link.exists():os.symlink(moments.resolve(),link,target_is_directory=True)
        import qualify_batched_support
        sys.argv=['qualify','--compute-host',a.compute_host,'--case',str(a.case),'--model',str(a.source_model),'--cascade',str(a.archive),
            '--candidate-model',str(model),'--output',str(workflow),'--workers',str(a.workers),'--target',str(a.target),
            '--maximum-states','250000','--maximum-polyad',str(a.maximum_polyad),'--maximum-rounds','64']
        qualify_batched_support.main()


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
