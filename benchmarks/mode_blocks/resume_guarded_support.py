"""Resume a saved cascade while admitting explicitly required resonant parents.

Each stage preserves its input model and journal. A support guard requests an
extension; only a qualified moment migration permits the next probability run.
"""
import argparse,contextlib,fcntl,gc,importlib.util,json,socket,sys,time,traceback
from pathlib import Path
from threadpoolctl import threadpool_limits
from requalify_cascade import atomic


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('case','model','cascade','requests','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--compute-host',required=True);p.add_argument('--workers',type=int,default=16)
    p.add_argument('--target',type=float,default=.005);p.add_argument('--maximum-rounds',type=int,default=16)
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    if a.workers<1 or a.maximum_rounds<1 or not 0<a.target<1:raise ValueError('Positive resources and a fractional target required')
    a.output.mkdir(parents=True,exist_ok=True)
    lock=(a.output/'owner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.time();root=Path(__file__).parent;modules={}
    fixed=dict(case=str(a.case.resolve()),model=str(a.model.resolve()),cascade=str(a.cascade.resolve()),
        requests=str(a.requests.resolve()),target=a.target)
    config=a.output/'configuration.json'
    if config.exists():assert json.loads(config.read_text())==fixed
    else:atomic(config,fixed)
    state_file=a.output/'state.json'
    state=json.loads(state_file.read_text()) if state_file.exists() else dict(
        source_model=str(a.model),source_cascade=str(a.cascade),candidate_model=str(a.model),requests=str(a.requests),round=0)
    completed=a.output/'status.json'
    if completed.exists() and json.loads(completed.read_text()).get('phase')=='finite-reference-cascade-verified':
        receipt=json.loads((Path(state['source_cascade'])/'status.json').read_text())
        if not receipt.get('cascade_probabilities_qualified'):raise ValueError('Completed cascade receipt disagrees')
        print(completed.read_text(),flush=True);return
    def status(phase,**kw):
        r=dict(phase=phase,elapsed_s=time.time()-started,**state,**kw)
        atomic(a.output/'status.json',r);print(json.dumps(r),flush=True)
    def run(name,arguments,log):
        if name not in modules:
            program=root/(name+'.py');key='_guarded_support_'+name
            spec=importlib.util.spec_from_file_location(key,program)
            module=importlib.util.module_from_spec(spec);sys.modules[key]=module;spec.loader.exec_module(module);modules[name]=module
        previous=sys.argv
        with log.open('a') as stream,contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream),threadpool_limits(limits=1):
            try:
                sys.argv=[name,*map(str,arguments)];modules[name].main();code=0
            except SystemExit as error:code=int(error.code or 0)
            except Exception:traceback.print_exc();code=1
            finally:sys.argv=previous
        gc.collect();return code
    common=['--compute-host',a.compute_host,'--case',a.case,'--workers',a.workers]
    for number in range(state['round'],state['round']+a.maximum_rounds):
        state['round']=number;directory=a.output/f'round_{number:03d}';directory.mkdir(exist_ok=True)
        extension=directory/'extension'
        status('extending-required-support')
        if not (extension/'support_validation.json').exists():
            code=run('extend_resonant_support',[*common,'--model',state['candidate_model'],
                '--requests',state['requests'],'--output',extension],directory/'extension.log')
            if code:status('support-extension-failed');raise SystemExit(code)
        candidate=extension/'model';moments=directory/'moments'
        status('qualifying-saved-moment-update')
        if not (moments/'refresh_validation.json').exists():
            code=run('refresh_supported_reference',[*common,'--old-model',state['source_model'],
                '--new-model',candidate,'--archive',state['source_cascade'],'--output',moments],directory/'moments.log')
            if code:
                needed=moments/'required_support.json'
                if not needed.exists():status('saved-moment-update-failed');raise SystemExit(code)
                state.update(candidate_model=str(candidate),requests=str(needed),round=number+1)
                atomic(state_file,state);continue
        receipt=json.loads((moments/'refresh_validation.json').read_text())
        if not receipt.get('verified'):raise ValueError('Unqualified saved moment update')
        cascade=directory/'cascade';status('acquiring-guarded-probabilities')
        code=run('continue_supported_cascade',[*common,'--old-model',state['source_model'],'--model',candidate,
            '--archive',state['source_cascade'],'--moments',moments,'--output',cascade,'--target',a.target],directory/'cascade.log')
        if code==0:
            report=json.loads((cascade/'status.json').read_text())
            if not report.get('cascade_probabilities_qualified'):raise ValueError('Cascade did not qualify')
            state.update(source_model=str(candidate),source_cascade=str(cascade),candidate_model=str(candidate),round=number+1)
            atomic(state_file,state)
            status('finite-reference-cascade-verified',support_stability_qualified=False);return
        needed=cascade/'required_support.json'
        if not needed.exists():status('probability-acquisition-failed');raise SystemExit(code)
        state.update(source_model=str(candidate),source_cascade=str(cascade),candidate_model=str(candidate),
                     requests=str(needed),round=number+1)
        atomic(state_file,state)
    status('resource-limit-before-qualification');raise SystemExit(2)


if __name__=='__main__':main()
