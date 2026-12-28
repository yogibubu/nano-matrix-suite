"""Compare fresh controls against immutable forecasts, without refitting."""
from pathlib import Path
import argparse,hashlib,json,socket
import numpy as np
from fit_torsions import torsion_observation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('frozen','proposal','geometry_proposal','jobs','output'):p.add_argument(key,type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    frozen=json.loads(a.frozen.read_text());plan=json.loads(a.proposal.read_text());geometry=json.loads(a.geometry_proposal.read_text())
    if hashlib.sha256(a.proposal.read_bytes()).hexdigest()!=frozen['proposal_sha256']:raise ValueError('Frozen proposal mismatch')
    data=[];pending=[];records=[]
    for item in plan['files']:
        folder=a.jobs/Path(item['file']).stem;execution=folder/'execution.json'
        if not execution.exists() or json.loads(execution.read_text())['status']!='completed':pending.append(item['file']);continue
        status=json.loads(execution.read_text())
        if status['started_utc']<=frozen['frozen_utc']:raise ValueError('Controls acquired before freeze')
        if status['input_sha256']!=item['sha256']:raise ValueError('Control input mismatch')
        path=folder/Path(item['file']).with_suffix('.fchk').name
        data.append(torsion_observation(path,np.deg2rad(item['relative_angles_deg']).tolist(),'validation',geometry));records.append(status)
    result=dict(host=socket.getfqdn(),frozen_sha256=hashlib.sha256(a.frozen.read_bytes()).hexdigest(),new_electronic_jobs=0,refitting=False,pending=pending,observations=data,execution=records,candidates=[],selected=None)
    if pending:
        result['status']='awaiting-completed-controls';a.output.write_text(json.dumps(result,indent=2)+'\n');print(result['status']);return
    unit=219474.6313705;reference=frozen['observations'][0]['energy'];target=np.column_stack([(np.asarray([r['energy'] for r in data])-reference)*unit,np.asarray([r['gradient'] for r in data])*unit])
    passed=[]
    for index,c in enumerate(frozen['candidates']):
        err=np.asarray(c['forecast_energy_gradient_cm'])-target;e=float(abs(err[:,0]).max());g=float(abs(err[:,1:]).max());audit=c['local_fit_audit']
        rank_ok=audit is None or audit['nonlinear_jacobian_rank']==audit['nonlinear_parameters']
        ok=c['training_passed'] and rank_ok and e<=frozen['energy_gate_cm'] and g<=frozen['gradient_gate_cm_per_rad']
        row=dict(index=index,family=c['family'],lengthscale=c['lengthscale'],relative_noise=c['relative_noise'],maximum_energy_error_cm=e,maximum_gradient_error_cm_per_rad=g,errors_energy_gradient_cm=err.tolist(),qualified_energy_gradient=ok)
        result['candidates'].append(row)
        if ok:passed.append((('scalar','affine','diagonal','full').index(c['family']),-c['lengthscale'],-c['relative_noise'],index))
    result['energy_gradient_passing_indices']=[x[-1] for x in sorted(passed)]
    result['status']='energy-gradient-qualified-awaiting-landscape' if passed else 'independent-validation-not-passed'
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(result['status']);print(json.dumps(sorted(result['candidates'],key=lambda r:max(r['maximum_energy_error_cm']/50,r['maximum_gradient_error_cm_per_rad']/250))[:6],indent=2))

if __name__=='__main__':main()
