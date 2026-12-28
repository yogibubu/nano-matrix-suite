"""Execute only the exact 24-input mixed completion explicitly approved by user."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import hashlib
import json
import numpy as np
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_reference import execute, METHOD, write_frozen
from fluoroethylene_acquire import aligned_point
from matrix_dvr.analytic_fit_policy import validate_sample_plan


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--campaign',type=Path,required=True)
    args=parser.parse_args();host=require_compute_host();root=args.campaign.resolve()
    plan_path=root/'proposed_mixed_completion.json'
    digest=hashlib.sha256(plan_path.read_bytes()).hexdigest()
    if digest!=(root/'proposed_mixed_completion.sha256').read_text().strip():
        raise ValueError('proposed plan fingerprint changed')
    authorization=json.loads((root/'mixed_completion_authorization.json').read_text())
    if authorization.get('approved') is not True or authorization['plan_sha256']!=digest:
        raise ValueError('explicit approval for this exact plan is required')
    plan=json.loads(plan_path.read_text())
    points=plan['points']
    if len(points)!=24 or plan['maximum_new_frequency_jobs']!=24:
        raise ValueError('only the approved 24-point extension is allowed')
    validate_sample_plan(sample_count=81,sample_budget=81,adaptive_qm=False)
    # Check every input before any job can start.
    for point in points:
        path=root/'proposed_mixed_inputs'/(point['name']+'.gjf')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=point['input_sha256']:
            raise ValueError('approved input changed: '+point['name'])
    ref=json.loads((root/'reference.json').read_text())
    x=np.array(ref['reference_xyz_bohr']);t=np.array(ref['tangent_bohr'])
    def run(point):
        name=point['name']
        execute(root,name,METHOD+' Freq Density=Current Guess=Read',
            prepared_input=root/'proposed_mixed_inputs'/(name+'.gjf'),
            authorized_by=authorization['user_reply']+'; approved finite plan SHA256 '+digest)
        return name
    print('VERIFIED HOST',host,'APPROVED PLAN',digest,flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(run,point) for point in points]
        for future in as_completed(futures):print('AVAILABLE',future.result(),flush=True)
    values={}
    for point in points:
        q=np.array(point['q']);desired=x+np.einsum('aik,k->ai',t,q)
        values[point['name']]=aligned_point(root/(point['name']+'.fchk'),desired,t)
    write_frozen(root/'mixed_acquired_derivatives.json',values)
    print('MIXED ACQUISITION COMPLETE',len(values),flush=True)


if __name__=='__main__':main()
