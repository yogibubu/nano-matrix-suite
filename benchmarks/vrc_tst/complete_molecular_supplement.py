"""Complete one exact geometric supplement and merge its unchanged parent.

This composes existing electronic, root, stability and fit owners. It never
adds a geometry, changes a control role or alters an acceptance criterion.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time
from two_molecular_reactions import host_identity,launch_electronic_plan


def alive(path):
    if not path.exists():return False
    pid=json.loads(path.read_text())['pid']
    result=subprocess.run(['ps','-p',str(pid),'-o','stat='],capture_output=True,text=True)
    return bool(result.stdout.strip() and 'Z' not in result.stdout)


def wait_acquisition(root, *, timeout=10800):
    request=json.loads((root/'electronic/request.json').read_text())
    started=time.monotonic();restarts=0
    while True:
        missing=[j['id'] for j in request['jobs']
                 if not (root/'electronic/results'/j['id']/'result.json').exists()]
        if not missing:return
        if not alive(root/'electronic/launch.json'):
            if restarts==2:raise RuntimeError('fixed electronic points remain incomplete: '+str(missing))
            launch_electronic_plan(root);restarts+=1
        if time.monotonic()-started>timeout:
            raise TimeoutError('fixed electronic acquisition remains incomplete; checkpoints preserved')
        time.sleep(10)


def assemble(case,parent,supplement,target,*,variants=('compact','grouped','double-exponential')):
    from matrix_core import atomic_json_write,sha256_file
    from fit_molecular_capture import stage
    target.mkdir(parents=True,exist_ok=True)
    for name in ('complex.xyzin','construction.json'):
        shutil.copy2(parent/name,target/name)
    electronic=json.loads((supplement/'expanded_design_request.json').read_text())
    requests=[json.loads((r/'root_replay_request.json').read_text()) for r in (parent,supplement)]
    jobs={j['id']:(r,j) for r,q in zip((parent,supplement),requests) for j in q['jobs']}
    if len(jobs)!=len(electronic['jobs']):
        raise ValueError('parent and supplement do not partition the frozen expanded design')
    (target/'electronic').mkdir(exist_ok=True)
    (target/'root_followed').mkdir(exist_ok=True)
    atomic_json_write(target/'electronic/request.json',electronic,allow_nan=False)
    ordered=[]
    for job in electronic['jobs']:
        source,replay_job=jobs[job['id']]
        packet=source/'root_followed'/job['id']/'result.json'
        if json.loads(packet.read_text())['input']!=job:
            raise ValueError('expanded design changed a retained electronic geometry or role')
        link=target/'root_followed'/job['id']
        destination=packet.parent.resolve()
        if link.is_symlink():
            if link.resolve()!=destination:raise ValueError('existing retained-point link changed')
        elif link.exists():raise ValueError('do not replace a retained electronic directory')
        else:link.symlink_to(destination,target_is_directory=True)
        ordered.append(replay_job)
    root_request=dict(requests[0],jobs=ordered,
        electronic_request_sha256=sha256_file(target/'electronic/request.json'),
        assembled_from_qualified_fixed_designs=True,
        source_root_request_sha256={str(r):sha256_file(r/'root_replay_request.json') for r in (parent,supplement)})
    atomic_json_write(target/'root_replay_request.json',root_request,allow_nan=False)
    atomic_json_write(target/'root_replay_progress.json',dict(total=len(ordered),
        completed=[dict(id=j['id']) for j in ordered],failed=[]),allow_nan=False)
    audits=[json.loads((r/'final_stability_audit.json').read_text()) for r in (parent,supplement)]
    if any(not a['complete'] or not a['all_final_determinants_stable'] for a in audits):
        raise ValueError('every retained final determinant must pass native stability')
    rows=[row for a in audits for row in a['results']]
    atomic_json_write(target/'final_stability_audit.json',dict(total=len(rows),results=rows,
        failures=[],complete=True,all_final_determinants_stable=True),allow_nan=False)
    stage(case,target,root_followed=True)
    observations=target/'fit_root_followed/endpoints.npz'
    for variant in variants:
        parameter_file=parent/'fit_root_followed'/variant/'physical_checkpoint.json'
        out=target/'fit_root_followed'/variant;out.mkdir(exist_ok=True)
        initialization=out/'physical_initialization.json'
        if not initialization.exists():
            atomic_json_write(initialization,dict(observations_sha256=sha256_file(observations),
                parent_parameter_file=str(parameter_file),parent_parameter_sha256=sha256_file(parameter_file),
                parameters=json.loads(parameter_file.read_text())['parameters']),allow_nan=False)
    atomic_json_write(target/'assembly_manifest.json',dict(parent=str(parent),supplement=str(supplement),
        parent_controls_unchanged=True,training_count=electronic['training_count'],
        excluded_count=electronic['excluded_count'],original_points_recomputed=0,
        electronic_request_sha256=sha256_file(target/'electronic/request.json')),
        allow_nan=False)


def complete(case,parent,root,target):
    from matrix_core import atomic_json_write
    from replay_molecular_roots import prepare,launch,point
    from audit_molecular_root_stability import run as audit_stability
    from finish_molecular_capture_fit import finish
    host_identity();wait_acquisition(root)
    prepare(case,root,fragment_reference_root=parent,workers=16,threads=1)
    launch(root)
    started=time.monotonic()
    while True:
        progress_path=root/'root_replay_progress.json'
        if progress_path.exists():
            p=json.loads(progress_path.read_text())
            if len(p['completed'])+len(p['failed'])==p['total']:break
        if not alive(root/'root_replay_launch.json'):
            raise RuntimeError('finite root replay stopped before recording all jobs')
        if time.monotonic()-started>10800:raise TimeoutError('finite root replay remains incomplete')
        time.sleep(10)
    q=json.loads((root/'root_replay_request.json').read_text())
    for job in q['jobs']:
        if (root/'root_followed'/job['id']/'result.json').exists():continue
        for attempt in range(2):
            try:point((job,str(root),q['host'],1));break
            except Exception:
                if attempt==1:raise
    audit_stability(root)
    assemble(case,parent,root,target)
    finish(case,target,fit_workers=3)
    atomic_json_write(root/'supplement_completion.json',dict(complete=True,target=str(target),
        original_points_recomputed=0,controls_unchanged=True),allow_nan=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('case','parent','root','target'):parser.add_argument(name,type=Path)
    args=parser.parse_args();complete(*(getattr(args,n).resolve() for n in ('case','parent','root','target')))
