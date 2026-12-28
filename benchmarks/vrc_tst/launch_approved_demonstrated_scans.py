"""Launch only the user's approved, frozen eight-point radial list per case.

Reuses the exact acquisition executable and electronic owners of the completed
finite molecular acquisition. Scientific settings and parent roles are fixed.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from two_molecular_reactions import host_identity


def launch(proposal_path,parent,output):
    host=host_identity()
    from matrix_core import (atomic_json_write,sha256_file,CalculationResources,
        CalculationLaunchPlan,authorize_calculation_launch,write_calculation_authorization_bundle,
        CALCULATION_AUTHORIZATION_BUNDLE_ENV)
    from matrix_gui.calculation_gateway import prepare_gateway_command
    proposal=json.loads(proposal_path.read_text())
    source=parent/'electronic/request.json'
    if (proposal['parent_request_sha256']!=sha256_file(source)
            or proposal['new_nuclear_geometries']!=8 or len(proposal['jobs'])!=8
            or any(j['role']!='training' for j in proposal['jobs'])):
        raise ValueError('only the exact approved eight-point list per case is authorized')
    original=json.loads(source.read_text())
    for path,digest in original['implementation_sha256'].items():
        if sha256_file(path)!=digest:raise ValueError('the demonstrated electronic implementation changed')
    output.mkdir(parents=True,exist_ok=True)
    for name in ('complex.xyzin','construction.json'):
        target=output/name
        if target.exists() and sha256_file(target)!=sha256_file(parent/name):
            raise ValueError('existing radial completion belongs to another molecule')
        if not target.exists():shutil.copyfile(parent/name,target)
    work=output/'electronic';work.mkdir(exist_ok=True)
    request=dict(original,jobs=proposal['jobs'],training_count=8,excluded_count=0,electronic_job_count=8,
        geometric_selector='approved fixed-orientation rays at the existing five radial nodes; no fitted-PES selection',
        parent_request=str(source),parent_request_sha256=sha256_file(source),
        approved_proposal_sha256=sha256_file(proposal_path),requires_native_root_replay=True,
        automatic_budget_expansion=False)
    path=work/'request.json'
    if path.exists() and json.loads(path.read_text())!=request:raise ValueError('approved electronic list changed')
    atomic_json_write(path,request,allow_nan=False)
    expanded=dict(original,jobs=original['jobs']+proposal['jobs'],
        training_count=original['training_count']+8,electronic_job_count=len(original['jobs'])+8)
    atomic_json_write(output/'expanded_design_request.json',expanded,allow_nan=False)
    driver=Path(next(p for p in original['implementation_sha256'] if Path(p).name=='acquire_electronic_points.py'))
    prepared=prepare_gateway_command(protocol='surface.scan.v1',command=(sys.executable,str(driver),str(path)),
        backend='unchanged native PySCF MC-PDFT E/G',input_path=path,
        resources=CalculationResources(1,1,8.,concurrent_jobs=8),host=host['fqdn'],workdir=work)
    plan=prepared.launch_plan
    atomic_json_write(work/'launch_plan.json',plan.to_dict(),allow_nan=False)
    record=work/'launch.json'
    if record.exists():
        previous=json.loads(record.read_text())
        if previous['request_sha256']!=sha256_file(path):raise ValueError('existing launch uses another request')
        command=subprocess.run(['ps','-p',str(previous['pid']),'-o','command='],capture_output=True,text=True).stdout
        if str(path) in command:return previous
    authorization=authorize_calculation_launch(plan,approved_plan_sha256=plan.sha256,
        authorized_by='user explicit approval, 2026-12-11: Autorizzo i 16 punti; eight frozen points in each of two approved proposals')
    bundle=write_calculation_authorization_bundle(work/'authorization.json',plan,authorization)
    environment=dict(os.environ)
    environment[CALCULATION_AUTHORIZATION_BUNDLE_ENV]=str(bundle)
    environment.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    with (work/'acquisition.log').open('a') as log:
        process=subprocess.Popen(plan.command,cwd=work,env=environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    result=dict(pid=process.pid,request_sha256=sha256_file(path),plan_sha256=plan.sha256)
    atomic_json_write(record,result,allow_nan=False)
    atomic_json_write(output/'explicit_approval.json',dict(authorized=True,
        user_statement='Autorizzo i 16 punti',date='2026-12-11',
        proposal_sha256=sha256_file(proposal_path),new_points_in_this_case=8,total_user_cap=16,
        additional_points_authorized=False,parent_controls_unchanged=True),allow_nan=False)
    print(json.dumps(result),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('proposal','parent','output'):p.add_argument(name,type=Path)
    a=p.parse_args();launch(a.proposal.resolve(),a.parent.resolve(),a.output.resolve())
