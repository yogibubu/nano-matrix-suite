"""Resume the approved fixed points through the existing root/audit/stage chain."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time
from two_molecular_reactions import host_identity


def complete(case,parent,root,target,fragment_root):
    host_identity()
    from complete_molecular_supplement import wait_acquisition,alive,assemble
    from replay_molecular_roots import prepare,launch,point
    from audit_molecular_root_stability import run as audit_stability
    approval=json.loads((root/'explicit_approval.json').read_text())
    if not approval['authorized'] or approval['new_points_in_this_case']!=8:
        raise ValueError('the exact approved geometry cap is required')
    wait_acquisition(root)
    prepare(case,root,fragment_reference_root=fragment_root,workers=8,threads=1)
    launch(root)
    started=time.monotonic()
    while True:
        path=root/'root_replay_progress.json'
        if path.exists():
            progress=json.loads(path.read_text())
            if len(progress['completed'])+len(progress['failed'])==progress['total']:break
        if not alive(root/'root_replay_launch.json'):raise RuntimeError('fixed root replay stopped; checkpoints retained')
        if time.monotonic()-started>10800:raise TimeoutError('fixed root replay incomplete; checkpoints retained')
        time.sleep(10)
    request=json.loads((root/'root_replay_request.json').read_text())
    for job in request['jobs']:
        if (root/'root_followed'/job['id']/'result.json').exists():continue
        for retry in range(2):
            try:point((job,str(root),request['host'],1));break
            except Exception:
                if retry==1:raise
    audit_stability(root)
    assemble(case,parent,root,target)
    # Reuse completed physical parameters in the identical two-start fitter.
    source_profile=parent/'demonstrated_procedure'
    while not all((source_profile/f'physical{i}.json').exists() for i in range(2)):
        if time.monotonic()-started>10800:raise TimeoutError('parent physical starts are not finished')
        time.sleep(10)
    profile=target/'demonstrated_procedure';profile.mkdir(exist_ok=True)
    for i in range(2):
        source=source_profile/f'physical{i}_checkpoint.json';destination=profile/source.name
        if not destination.exists():shutil.copyfile(source,destination)
    source=parent/'fit_root_followed/grouped/physical_checkpoint.json'
    destination=target/'fit_root_followed/grouped/physical_checkpoint.json'
    if not destination.exists():shutil.copyfile(source,destination)
    (root/'approved_electronic_completion.json').write_text(json.dumps(dict(
        complete=True,new_nuclear_geometries=8,target=str(target),
        original_points_recomputed=0,controls_unchanged=True,physical_checkpoints_reused=True),indent=2)+'\n')
    print(json.dumps(dict(complete=True,target=str(target))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('case','parent','root','target','fragment_root'):p.add_argument(name,type=Path)
    a=p.parse_args();complete(*(getattr(a,n).resolve() for n in ('case','parent','root','target','fragment_root')))
