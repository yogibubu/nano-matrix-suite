"""Prepare, but never launch, a finite geometric supplement for a failed fit.

Retain every parent geometry and its role. Only the additional fixed Sobol
training configurations enter the proposed electronic request. The complete
32-configuration control set stays excluded from fitting and model selection.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
from two_molecular_reactions import host_identity,prepare_electronic_plan


def prepare(case, parent, output, *, training_multiplier=3):
    from matrix_core import atomic_json_write,sha256_file,CalculationResources
    from matrix_gui.calculation_gateway import prepare_gateway_command
    host=host_identity()
    manifest_path=output/'supplement_manifest.json'
    source=parent/'electronic/request.json'
    if manifest_path.exists():
        prior=json.loads(manifest_path.read_text())
        if (prior['parent_request_sha256']!=sha256_file(source)
                or prior['training_multiplier']!=training_multiplier):
            raise ValueError('existing supplement proposal has different inputs')
        return prior
    output.mkdir(parents=True,exist_ok=True)
    for name in ('complex.xyzin','construction.json'):
        shutil.copy2(parent/name,output/name)
    prepare_electronic_plan(case,output,training_multiplier=training_multiplier)
    target=output/'electronic/request.json'
    expanded=json.loads(target.read_text());old=json.loads(source.read_text())
    old_jobs={j['id']:j for j in old['jobs']}
    expanded_jobs={j['id']:j for j in expanded['jobs']}
    if any(expanded_jobs.get(key)!=job for key,job in old_jobs.items()):
        raise ValueError('expanded geometric design changed a parent job or its role')
    new=[j for j in expanded['jobs'] if j['id'] not in old_jobs]
    if not new or any(j['role']!='training' for j in new):
        raise ValueError('a supplement may add only declared training geometries')
    atomic_json_write(output/'expanded_design_request.json',expanded,allow_nan=False)
    request=dict(expanded,jobs=new,training_count=len(new),excluded_count=0,
        electronic_job_count=len(new),parent_request_sha256=sha256_file(source),
        parent_request=str(source),retained_parent_training_count=old['training_count'],
        retained_parent_excluded_count=old['excluded_count'],
        requires_native_root_replay=True,authorization_required=True,
        automatic_budget_expansion=False)
    atomic_json_write(target,request,allow_nan=False)
    driver=Path(__file__).with_name('acquire_electronic_points.py').resolve()
    plan=prepare_gateway_command(protocol='surface.scan.v1',
        command=(sys.executable,str(driver),str(target)),backend='PySCF MC-PDFT saved E/G supplement',
        input_path=target,resources=CalculationResources(1,1,8.,concurrent_jobs=16),
        host=host['fqdn'],workdir=target.parent)
    atomic_json_write(target.parent/'launch_plan.json',plan.launch_plan.to_dict(),allow_nan=False)
    manifest=dict(schema='matrix.vrc.finite-supplement-proposal.v1',proposal_only=True,
        authorized=False,launched=False,training_multiplier=training_multiplier,
        parent_request_sha256=sha256_file(source),new_nuclear_geometries=len(new),
        retained_training_count=old['training_count'],retained_control_count=old['excluded_count'],
        final_training_count=expanded['training_count'],parent_jobs_exactly_unchanged=True,
        selector='extended fixed Sobol prefixes; identical nodes, seeds, exposure and overlap exclusions',
        fitted_field_used_for_selection=False,request_sha256=sha256_file(target),
        launch_plan_sha256=plan.launch_plan.sha256,
        electronic_and_root_criteria='same tBP86/cc-pVDZ, finite native Sigma/Pi root search, final determinant stability and force precision',
        fit_energy_gate_hartree=1.e-4,fit_projected_gradient_gate_au=1.e-4,
        fit_success_guaranteed=False)
    atomic_json_write(manifest_path,manifest,allow_nan=False)
    print(json.dumps(manifest),flush=True)
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',type=Path);parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args();prepare(args.case.resolve(),args.parent.resolve(),args.output.resolve())
