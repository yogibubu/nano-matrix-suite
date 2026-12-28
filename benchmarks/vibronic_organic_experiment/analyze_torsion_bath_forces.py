"""Rank torsion/bath forces from the existing finite electronic acquisition."""
from pathlib import Path
import argparse,json,socket
import numpy as np
from scipy.fft import dstn
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_dvr.rigid_rotor_metric import RigidRotorMetric
from matrix_trinity.periodic_bath_response import fit_periodic_bath_forces,periodic_force_design

CM=219474.6313705


def rotate_vectors(vectors,xyz,angles,plan):
    result=np.array(vectors,copy=True).reshape(len(xyz),3,-1)
    for q,(left,right),ids in zip(angles,plan['central_bonds'],plan['rotating_atom_indices_zero_based']):
        axis=xyz[right-1]-xyz[left-1];axis/=np.linalg.norm(axis);v=result[ids];cross=np.cross(axis[None,:,None],v,axisa=1,axisb=1,axisc=1);parallel=np.einsum('c,acj->aj',axis,v)[:,None,:]*axis[None,:,None];result[ids]=v*np.cos(q)+cross*np.sin(q)+parallel*(1-np.cos(q))
    return result.reshape(len(xyz)*3,-1)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    a.output.mkdir(exist_ok=True);field=np.load(a.root/'torsion-refinements-44/native-fields.npz');plan=json.loads((a.root/'torsion-validation-refresh-proposal/proposal.json').read_text());frozen=json.loads((a.root/'torsion-frozen-44.json').read_text());fit=json.loads((a.root/'torsion-fit-40/fit-report.json').read_text());controls=json.loads((a.root/'torsion-validation-44.json').read_text());source=np.load(a.root/'torsion-thermal-sensitivity-44-basis71.npz');e=source['energies_cm'];pops=np.exp(-(e-e[0])/(.6950348004861274*298.15));pops/=pops.sum();keep=np.searchsorted(np.cumsum(pops),1-1e-10)+1;u=dstn(source['sine_coefficients'][:,:keep].reshape(71,71,keep),type=1,axes=(0,1),norm='ortho').reshape(5041,keep);density=(u*u)@pops[:keep];nodes=np.linspace(-75,75,73)[1:-1]*np.pi/180;points=np.stack(np.meshgrid(nodes,nodes,indexing='ij'),axis=-1).reshape(-1,2);offset=np.deg2rad([8.673265-37.07872,-8.670543+37.07931]);report=dict(host=socket.getfqdn(),new_electronic_jobs=0,force_data='Completed Cartesian gradients; held-out records excluded from fitting',states={});arrays={}
    for si,label in enumerate(('S0','S1')):
        records=fit['states']['S0']['observations'] if si==0 else frozen['observations']+controls['observations'];xyz=field[f'xyz{si}'];mass=field[f'mass{si}'];normal=field[f'normal_map{si}'];freq=field[f'frequencies{si}'];rotor=RigidRotorMetric(xyz,mass*1822.888486209,tuple(tuple(v-1 for v in pair) for pair in plan['central_bonds']),tuple(tuple(v) for v in plan['rotating_atom_indices_zero_based']));observed=[]
        for record in records:
            blocks=_read_fchk_blocks(Path(record['path']));r=np.asarray(blocks['Current cartesian coordinates']).reshape(-1,3);grad=np.asarray(blocks['Cartesian Gradient']).reshape(-1,3);target=rotor.geometry_and_tangents(np.array([record['phases']]))[0][0];cx=np.average(r,axis=0,weights=mass);cy=np.average(target,axis=0,weights=mass);U,_,VT=np.linalg.svd(((r-cx)*mass[:,None]).T@(target-cy));rotation=U@np.diag([1,1,np.linalg.det(U@VT)])@VT;(r-cx)@rotation+cy;gradient=(grad@rotation).ravel();basis=rotate_vectors(normal,xyz,record['phases'],plan);observed.append(gradient@basis*CM)
        observed=np.array(observed);reference=observed[0];train=np.array([r['purpose']=='fit' for r in records]);q=np.array([r['phases'] for r in records]);energy=np.array([r['energy']-records[0]['energy'] for r in records])*CM;weights=1/(1+(energy/1500.)**2);coef=fit_periodic_bath_forces(q[train],observed[train],reference,weights=weights[train]);design,_=periodic_force_design(q);pred=reference+design@coef;domain=points+(offset if si==0 else 0);X,_=periodic_force_design(domain);force=X@coef;score=density@(.5*force**2/freq);order=np.argsort(score)[::-1];cumulative=np.cumsum(score[order])/score.sum();row=dict(training_count=int(train.sum()),reserved_count=int((~train).sum()),free_coefficients_per_bath_mode=coef.shape[0],training_force_RMS_cm=float(np.sqrt(np.mean((pred[train]-observed[train])**2))),reserved_force_RMS_cm=float(np.sqrt(np.mean((pred[~train]-observed[~train])**2))),total_mean_relaxation_magnitude_cm=float(score.sum()),ranked_modes=[dict(index=int(j),frequency_cm=float(freq[j]),mean_relaxation_cm=float(score[j]),cumulative_fraction=float(cumulative[k])) for k,j in enumerate(order)],reserved=[dict(angles_degree=np.rad2deg(q[i]).tolist(),energy_cm=float(energy[i]),force_RMS_cm=float(np.sqrt(np.mean((pred[i]-observed[i])**2)))) for i in np.flatnonzero(~train)]);report['states'][label]=row;arrays[f'coefficients{si}']=coef;arrays[f'frequencies{si}']=freq;arrays[f'order{si}']=order;arrays[f'reference_force{si}']=reference;print(label,'mean response',score.sum(),'top modes',row['ranked_modes'][:5],flush=True)
    np.savez(a.output/'force-models.npz',**arrays);(a.output/'force-ranking.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
