"""Eight in-budget independent E/G/dipole checks; no automatic fit enrichment."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import numpy as np
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_reference import execute,METHOD,ATOMS
from fluoroethylene_acquire import BOHR,DEBYE,EH
from fluoroethylene_field import SparsePolynomial,FluoroethyleneGeometry
from matrix_gaussian.fchk import read_gaussian_fchk_point_result,_read_fchk_blocks


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--labels',nargs='+',default=['coarse','fine'])
    p.add_argument('--reuse-only',action='store_true',help='refuse to launch any electronic point')
    a=p.parse_args();host=require_compute_host();root=a.campaign.resolve()
    if not 1<=a.workers<=4:raise ValueError('maximum four concurrent jobs')
    ref=json.loads((root/'reference.json').read_text());plan=json.loads((root/'vpt2_acquisition_plan.json').read_text())
    if not (root/'field_fine.npz').exists():raise SystemExit('two-step derivative acquisition/fit is not complete')
    x=np.array(ref['reference_xyz_bohr']);t=np.array(ref['tangent_bohr']);flat=t.reshape(18,12)
    points=[point for point in plan['points'] if point['role']=='heldout']
    def run(point):
        desired=x+np.einsum('aik,k->ai',t,point['q'])
        geometry='\n'.join(atom+' '+' '.join(f'{value:.12f}' for value in row*BOHR) for atom,row in zip(ATOMS,desired))
        if a.reuse_only:
            log=root/(point['name']+'.log')
            if not log.exists() or 'Normal termination of Gaussian' not in log.read_text(errors='replace')[-4000:] or not (root/(point['name']+'.fchk')).exists():
                raise ValueError('completed held-out point required in reuse-only mode: '+point['name'])
        else:
            execute(root,point['name'],METHOD+' Force Density=Current Guess=Read',geometry,old=root/'vinyl_freq.chk')
        f=read_gaussian_fchk_point_result(root/(point['name']+'.fchk'))
        source=desired-desired.mean(axis=0);target=f.cartesian_coordinates_bohr-f.cartesian_coordinates_bohr.mean(axis=0)
        u,_,vt=np.linalg.svd(source.T@target);r=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
        if np.max(abs(source@r-target))>1e-7:raise ValueError('held-out geometry mismatch')
        transform=np.kron(np.eye(6),r.T)
        gradient=flat.T@transform.T@f.cartesian_gradient_hartree_per_bohr*EH
        blocks=_read_fchk_blocks(root/(point['name']+'.fchk'))
        dip=r@np.array(blocks['Dipole Moment'])*DEBYE
        return dict(name=point['name'],q=point['q'],energy_cm=(f.total_energy_hartree-ref['reference_energy_hartree'])*EH,
            gradient_cm=gradient.tolist(),dipole_debye=dip.tolist())
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        values=list(pool.map(run,points))
    result=dict(host=host,protocol='dvr-sparse-analytic-fit.v1',heldout_count=8,thresholds=dict(energy_cm=1.,gradient_cm=1.,dipole_D=2e-4),fields={})
    old_path=root/'field_validation.json'
    if old_path.exists():
        previous=json.loads(old_path.read_text())
        if previous['thresholds']!=result['thresholds']:raise ValueError('validation thresholds changed')
        result['fields'].update(previous['fields'])
    for label in a.labels:
        data=np.load(root/f'field_{label}.npz')
        polynomial_chart=str(data['polynomial_chart']) if 'polynomial_chart' in data else 'rectilinear'
        geometry=FluoroethyleneGeometry(ref) if polynomial_chart=='curvilinear' else None
        v=SparsePolynomial([np.array(0.)]+[data[f'force{i}_cm'] for i in range(1,7) if f'force{i}_cm' in data])
        dip=SparsePolynomial([data[f'dipole{i}_debye'] for i in range(6) if f'dipole{i}_debye' in data])
        rows=[]
        for value in values:
            q=np.array(value['q'])
            if geometry is not None:
                model_q,jac=geometry.inverse_rectilinear(q,jacobian=True)
                gradient=v.gradient(model_q)[0]@jac[0]
            else:model_q=q;gradient=v.gradient(q)[0]
            rows.append(dict(name=value['name'],energy_error_cm=float(v(model_q)[0]-value['energy_cm']),
                gradient_error_cm=float(np.max(abs(gradient-value['gradient_cm']))),
                gradient_error_components_cm=(gradient-np.array(value['gradient_cm'])).tolist(),
                reference_gradient_components_cm=value['gradient_cm'],dimensionless_q=value['q'],
                dipole_error_D=float(np.max(abs(dip(model_q)[0]-value['dipole_debye'])))))
        maxima=dict(energy_cm=max(abs(row['energy_error_cm']) for row in rows),gradient_cm=max(row['gradient_error_cm'] for row in rows),dipole_D=max(row['dipole_error_D'] for row in rows))
        passed=bool(all(maxima[key]<=result['thresholds'][key] for key in maxima))
        result['fields'][label]=dict(points=rows,maxima=maxima,passed=passed,
            field_sha256=hashlib.sha256((root/f'field_{label}.npz').read_bytes()).hexdigest())
        print('HELD OUT',label,maxima,'PASSED',passed,flush=True)
    result['passed']=all(result['fields'][label]['passed'] for label in a.labels)
    result['qualified_labels']=[label for label,value in result['fields'].items() if value['passed']]
    result['scope']='local finite VPT2 model checks, not proof of global electronic-field accuracy; no extra points launched on failure'
    result['gradient_definition']='dV/dq_i at the eight displaced held-out geometries; cm^-1 per dimensionless normal coordinate; not the optimization residual or a frequency error'
    (root/'field_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['passed']:raise SystemExit('finite analytic model fails held-out criteria; no automatic acquisition extension')


if __name__=='__main__':main()
