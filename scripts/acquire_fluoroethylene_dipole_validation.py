"""Run only the separately approved exact 36-Force validation proposal."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse
import hashlib
import json
import numpy as np
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_reference import execute,METHOD,write_frozen
from fluoroethylene_field import FluoroethyleneGeometry,BOHR
from fluoroethylene_acquire import EH,DEBYE
from matrix_gaussian.fchk import read_gaussian_fchk_point_result,_read_fchk_blocks
from matrix_dvr.analytic_fit_policy import validate_sample_plan


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,required=True)
    a=p.parse_args();host=require_compute_host();root=a.campaign.resolve()
    path=root/'proposed_dipole_validation36.json';digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=(root/'proposed_dipole_validation36.sha256').read_text().strip():raise ValueError('frozen proposal changed')
    authorization=json.loads((root/'dipole_validation36_authorization.json').read_text())
    if authorization.get('approved') is not True or authorization['plan_sha256']!=digest:raise ValueError('explicit approval of this exact plan required')
    plan=json.loads(path.read_text());points=plan['points']
    if len(points)!=36 or plan['maximum_new_force_jobs']!=36 or plan['maximum_new_frequency_jobs']!=0:raise ValueError('exactly the approved 36 Force jobs required')
    validate_sample_plan(sample_count=117,sample_budget=117,adaptive_qm=False)
    for point in points:
        inp=root/'proposed_dipole_validation36_inputs'/(point['name']+'.gjf')
        if hashlib.sha256(inp.read_bytes()).hexdigest()!=point['input_sha256']:raise ValueError('approved input changed')
    ref=json.loads((root/'reference.json').read_text());geometry=FluoroethyleneGeometry(ref)
    def run(point):
        name=point['name'];execute(root,name,METHOD+' Force Density=Current Guess=Read',
            prepared_input=root/'proposed_dipole_validation36_inputs'/(name+'.gjf'),
            authorized_by=authorization['user_reply']+'; exact approved plan SHA256 '+digest)
        f=read_gaussian_fchk_point_result(root/(name+'.fchk'));desired=np.array(point['xyz_angstrom'])/BOHR
        source=desired-desired.mean(axis=0);observed=f.cartesian_coordinates_bohr-f.cartesian_coordinates_bohr.mean(axis=0)
        u,_,vt=np.linalg.svd(source.T@observed);r=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
        if np.max(abs(source@r-observed))>1e-7:raise ValueError('acquired geometry/frame mismatch')
        blocks=_read_fchk_blocks(root/(name+'.fchk'));dip=r@np.array(blocks['Dipole Moment'])*DEBYE
        s,jval=geometry.valence(np.array(point['q_curvilinear'])[None]);_,j=geometry.embedded(s)
        tangent=np.einsum('paik,pkl->pail',j,jval)[0].reshape(18,12)
        gradient=np.kron(np.eye(6),r)@f.cartesian_gradient_hartree_per_bohr
        value=dict(name=name,q_curvilinear=point['q_curvilinear'],dipole_debye=dip.tolist(),
            energy_cm=float((f.total_energy_hartree-ref['reference_energy_hartree'])*EH),
            gradient_curvilinear_cm=(tangent.T@gradient*EH).tolist(),
            fchk_sha256=hashlib.sha256((root/(name+'.fchk')).read_bytes()).hexdigest())
        print('AVAILABLE',name,flush=True);return name,value
    print('VERIFIED HOST',host,'APPROVED PLAN',digest,flush=True)
    values={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(run,point) for point in points]
        for future in as_completed(futures):name,value=future.result();values[name]=value
    write_frozen(root/'dipole_validation36_acquired.json',dict(plan_sha256=digest,host=host,points=values))
    print('EXACT APPROVED DMS VALIDATION COMPLETE',len(values),flush=True)


if __name__=='__main__':main()
