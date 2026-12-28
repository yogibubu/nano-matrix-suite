"""Approximate equivalent-rotor symmetry with training-only model selection.

A convex sum of symmetry-projected and unrestricted kernels allows frozen
geometries to break ideal rotor symmetries. No external control values are
read or used to select the mixture, trend or correlation length.
"""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,itertools,json,socket,sys
import numpy as np
from scipy.linalg import null_space
from matrix_dvr.local_adiabatic_pair import LocalAdiabaticPair
from matrix_dvr.universal_periodic_kernel import fit_universal_periodic_kernel
from fit_torsions_universal import fourier_rows,prior_jets


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('frozen','reflection','fourier_module','output'):p.add_argument(name,type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    if a.output.exists():raise FileExistsError('Retain previous model-selection results')
    raw=json.loads(a.frozen.read_text());data=raw['observations'];model=LocalAdiabaticPair.from_dict(raw['candidates'][48]['gap_model']);original_phase=np.asarray(json.loads(a.reflection.read_text())['states']['S1']['reflection_origin_radian']);angle=.5*(original_phase[0]-original_phase[1]);phase=np.array([angle,-angle])
    q=np.asarray([r['phases'] for r in data]);target=np.column_stack([(np.asarray([r['energy'] for r in data])-data[0]['energy'])*219474.6313705,np.asarray([r['gradient'] for r in data])*219474.6313705/2])
    if len(data)!=23 or any(r['purpose']!='fit' for r in data):raise ValueError('Only approved training geometries permitted')
    spec=importlib.util.spec_from_file_location('architect_approximate_rotors',a.fourier_module);owner=importlib.util.module_from_spec(spec);sys.modules[spec.name]=owner;spec.loader.exec_module(owner)
    group=np.asarray([np.diag(sign)@perm for perm in (np.eye(2,dtype=int),np.array([[0,1],[1,0]])) for sign in itertools.product((-1,1),repeat=2)]);swap=np.array([[0,-1],[-1,0]])
    orders=np.array([[0,0],[1,0],[0,1]]);x=np.repeat(2*(q[1:]+phase),3,axis=0);o=np.tile(orders,(len(q)-1,1));weights=np.tile([1.,.3,.3],len(q)-1);c=np.repeat(2*phase[None],3,axis=0)
    near=np.linalg.norm((q-np.deg2rad([90.,90.]))/np.deg2rad([5.,5.]),axis=1)<=1.01;remaining=set(range(1,len(q)));deletion=[]
    while remaining:
        first=min(remaining);ids={first}|{j for j in remaining if np.linalg.norm((q[j]-q[first]@swap.T+np.pi/2)%np.pi-np.pi/2)<1e-7};remaining-=ids
        if not any(near[j] for j in ids):deletion.append([3*(j-1)+k for j in sorted(ids) for k in range(3)])
    anchor_sum=float(2*target[0,1:].sum());prior=prior_jets(q,model,group,anchor_sum,phase,4.);residual=target-prior
    axis=np.linspace(-np.pi/2,np.pi/2,31,endpoint=False);grid=np.array([(x,y) for x in axis for y in axis]);grid_prior=prior_jets(grid,model,group,anchor_sum,phase,4.)[:,0]
    result=dict(host=socket.getfqdn(),protocol='dvr-sparse-analytic-fit.v1',source_sha256=hashlib.sha256(a.frozen.read_bytes()).hexdigest(),driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),new_electronic_jobs=0,external_control_values_read=False,training_points=23,ideal_rotor_phase_radian=phase.tolist(),physical_plane_phase_radian=original_phase.tolist(),selection='Minimum worst normalized grouped background deletion error; fixed training gates and full-period grid floor -50 cm-1; trend rank and stronger regularization break ties',deletion_groups=deletion,candidates=[],selected=None)
    best=None
    for order in (2,3,4):
        for mixed in (1,2):
            waves=[(k,0) for k in range(1,order+1)]+[(0,k) for k in range(1,order+1)]+[(k,l) for k in range(1,mixed+1) for l in range(-mixed,mixed+1) if l]
            C=fourier_rows(owner,c,orders,waves,group);free=null_space(C);Phi=fourier_rows(owner,x,o,waves,group);u,s,vh=np.linalg.svd((Phi@free)*weights[:,None],full_matrices=False);rank=int(sum(s>s[0]*1e-10));transform=free@vh[:rank].T/s[:rank];A=Phi@transform
            all_rows=fourier_rows(owner,np.repeat(2*(q+phase),3,axis=0),np.tile(orders,(len(q),1)),waves,group)@transform;grid_rows=fourier_rows(owner,2*(grid+phase),np.zeros_like(grid,dtype=int),waves,group)@transform
            for length in (.3,.5,.7,1.,1.5,2.):
                for fraction in (.001,.01,.1):
                    for noise in (1e-6,1e-8):
                        try:
                            field,beta,audit=fit_universal_periodic_kernel(x,o,residual[1:].ravel(),lengthscales=[length,length],group=group,identity_fraction=fraction,weights=weights,trend_design=A,constraint_points=c,constraint_orders=orders,constraint_values=residual[0],relative_noise=noise,deletion_groups=deletion)
                            pred=np.column_stack([field.evaluate(2*(q+phase),d) for d in orders])+(all_rows@beta).reshape(-1,3)+prior;err=pred-target;e=float(abs(err[:,0]).max());g=float(2*abs(err[:,1:]).max());de=[]
                            for block in audit['deletion_groups']:
                                values=np.asarray(block['prediction_minus_observation']).reshape(-1,3);values[:,1:]*=2;de.append(values)
                            de=np.vstack(de);ce=float(abs(de[:,0]).max());cg=float(abs(de[:,1:]).max());score=max(ce/50,cg/250)
                            ge=grid_prior+grid_rows@beta+field.evaluate(2*(grid+phase));emin=float(ge.min());eligible=e<=50 and g<=250 and emin>=-50 and audit['maximum_constraint_residual']<=1e-3
                            candidate=dict(index=len(result['candidates']),trend_order=order,mixed_order=mixed,lengthscale=length,identity_fraction=fraction,relative_noise=noise,trend_rank=rank,training_maximum_energy_error_cm=e,training_maximum_gradient_error_cm_per_rad=g,deletion_maximum_energy_error_cm=ce,deletion_maximum_gradient_error_cm_per_rad=cg,deletion_score=score,grid_minimum_cm=emin,grid_maximum_cm=float(ge.max()),eligible_training_and_shape=eligible,reference_constraint_residual=audit['maximum_constraint_residual']);result['candidates'].append(candidate)
                            if eligible:
                                key=(score,rank,-noise)
                                if best is None or key<best[0]:best=(key,dict(candidate=candidate,gap_model=model.to_dict(),group=group.tolist(),anchor_sum_gradient_cm_per_rad=anchor_sum,phase_radian=phase.tolist(),image_multiplicity=4.,waves=waves,trend_coefficients_cm=(transform@beta).tolist(),kernel=field.to_dict(),background_deletion_errors_cm=de.tolist()))
                            print(candidate,flush=True)
                        except np.linalg.LinAlgError as error:result['candidates'].append(dict(index=len(result['candidates']),rejected_numerics=str(error),trend_order=order,mixed_order=mixed,lengthscale=length,identity_fraction=fraction,relative_noise=noise))
    result['selected']=None if best is None else best[1];result['status']='training-selected-awaiting-external-controls' if best else 'no-training-and-shape-eligible-model';result['completed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();a.output.write_text(json.dumps(result,indent=2)+'\n');print(result['status']);print(None if best is None else best[1]['candidate'])

if __name__=='__main__':main()
