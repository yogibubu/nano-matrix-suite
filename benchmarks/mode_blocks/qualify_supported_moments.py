"""Bounded, checkpointed support refinement and exact saved-moment update.

The selected controls guide support growth. A successful run qualifies the
moment migration and these controls, not a complete cascade or its convergence.
"""
import argparse,contextlib,fcntl,gc,importlib.util,json,socket,sys,time,traceback
from pathlib import Path
from threadpoolctl import threadpool_limits
from requalify_cascade import atomic


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('case','base-model','archive','seed-model','seed-audit','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--compute-host',required=True);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--maximum-rounds',type=int,default=8)
    p.add_argument('--audit-program',type=Path,default=Path(__file__).with_name('audit_resonant_support.py'))
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    if a.maximum_rounds<1:raise ValueError('Positive resource limit required')
    a.output.mkdir(parents=True,exist_ok=True)
    lock=(a.output/'owner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.time();model=a.seed_model;audit=a.seed_audit
    root=Path(__file__).parent
    modules={}
    def status(phase,**kw):
        report=dict(phase=phase,elapsed_s=time.time()-started,model=str(model),**kw)
        atomic(a.output/'status.json',report);print(json.dumps(report),flush=True)
    def run(program,arguments,log):
        # Keep the recursive native operators in this interpreter. Their
        # machine code cannot safely be restored from a disk cache, so a
        # new process for every stage repeatedly recompiles the same kernels.
        program=program.resolve()
        if program not in modules:
            name='_matrix_support_stage_'+program.stem
            spec=importlib.util.spec_from_file_location(name,program)
            module=importlib.util.module_from_spec(spec);sys.modules[name]=module
            spec.loader.exec_module(module);modules[program]=module
        previous=sys.argv
        with log.open('a') as stream:
            with contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream),threadpool_limits(limits=1):
                try:
                    sys.argv=[str(program),*map(str,arguments)]
                    modules[program].main();code=0
                except SystemExit as error:code=int(error.code or 0)
                except Exception:
                    traceback.print_exc();code=1
                finally:sys.argv=previous
        gc.collect()
        return code
    common=['--compute-host',a.compute_host,'--case',a.case]
    if not audit.exists() or not json.loads(audit.read_text()).get('complete'):
        status('auditing-initial-support')
        code=run(a.audit_program,[*common,'--model',model,'--inventory-model',a.base_model,
            '--archive',a.archive,'--output',audit.parent],a.output/'initial_audit.log')
        if code:status('initial-support-audit-failed');raise SystemExit(code)
    for number in range(a.maximum_rounds):
        directory=a.output/f'round_{number:03d}';directory.mkdir(exist_ok=True)
        report=json.loads(audit.read_text())
        if not report.get('complete'):raise ValueError('A completed selected-moment audit is required')
        failed=[row for row in report['records'] if not row['passed']]
        requests=None
        if failed:
            if any(None not in row['catalog_indices'] for row in failed):
                raise ValueError('Only independently identified outside-support partners can be admitted')
            requests=dict(occupations=[state for row in failed for state in row['occupations']],
                          pairs=[row['occupations'] for row in failed])
        else:
            refresh=directory/'moments'
            receipt=refresh/'refresh_validation.json'
            if not receipt.exists():
                status('qualifying-and-refreshing-saved-moments',round=number)
                code=run(root/'refresh_supported_reference.py',[*common,'--old-model',a.base_model,
                    '--new-model',model,'--archive',a.archive,'--output',refresh,'--workers',a.workers],directory/'refresh.log')
                if code:
                    needed=refresh/'required_support.json'
                    if not needed.exists():status('moment-update-failed',round=number);raise SystemExit(code)
                    requests=json.loads(needed.read_text())
            if requests is None:
                result=json.loads(receipt.read_text())
                if not result['verified']:raise ValueError('Moment migration did not qualify')
                # Removing one pole can expose a different largest moment.
                # Re-rank the updated archive before accepting its controls.
                updated_audit=directory/'updated_audit'
                path=updated_audit/'audit.json'
                if not path.exists() or not json.loads(path.read_text()).get('complete'):
                    status('auditing-updated-moment-orders',round=number)
                    code=run(a.audit_program,[*common,'--model',model,'--archive',refresh,
                        '--output',updated_audit],directory/'updated_audit.log')
                    if code:status('updated-moment-audit-failed',round=number);raise SystemExit(code)
                failed=[row for row in json.loads(path.read_text())['records'] if not row['passed']]
                if not failed:
                    status('selected-controls-and-moment-update-qualified',round=number,
                           receipt=str(receipt),cascade_probabilities_qualified=False)
                    return
                if any(None not in row['catalog_indices'] for row in failed):
                    raise ValueError('Updated moment audit found an internal projector inconsistency')
                requests=dict(occupations=[state for row in failed for state in row['occupations']],
                              pairs=[row['occupations'] for row in failed])
        request=directory/'required_support.json'
        if request.exists():assert json.loads(request.read_text())==requests
        else:atomic(request,requests)
        destination=directory/'extension'
        if not (destination/'support_validation.json').exists():
            status('extending-support',round=number,required_contacts=len(requests['pairs']))
            code=run(root/'extend_resonant_support.py',[*common,'--model',model,'--output',destination,
                '--requests',request,'--workers',a.workers],directory/'extension.log')
            if code:status('support-extension-failed',round=number);raise SystemExit(code)
        model=destination/'model'
        destination=directory/'audit';audit=destination/'audit.json'
        if not audit.exists() or not json.loads(audit.read_text()).get('complete'):
            status('auditing-enlarged-support',round=number)
            code=run(a.audit_program,[*common,'--model',model,'--inventory-model',a.base_model,
                '--archive',a.archive,'--output',destination],directory/'audit.log')
            if code:status('support-audit-failed',round=number);raise SystemExit(code)
    status('resource-limit-before-qualification',rounds=a.maximum_rounds)
    raise SystemExit(2)


if __name__=='__main__':main()
