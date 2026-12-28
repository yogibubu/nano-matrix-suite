"""Select a physical-mean periodic kernel using training-only grouped deletion.

Existing external control observations are not read by this driver. A local
splitting prior is frozen from the five already approved near-gap training
geometries; grouped deletion assesses the remaining torsional background.
"""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,socket,sys
import numpy as np
from scipy.linalg import null_space
from matrix_dvr.local_adiabatic_pair import LocalAdiabaticPair
from matrix_dvr.universal_periodic_kernel import fit_universal_periodic_kernel,_transform


def fourier_rows(module,points,orders,waves,group):
    result=np.zeros((len(points),1+2*len(waves)))
    for transform in group:
        q,o,sign=_transform(points,orders,transform)
        for j,(v,d,s) in enumerate(zip(q,o,sign)):
            derivative=tuple(k for k,count in enumerate(d) for _ in range(count))
            result[j]+=s*module._fourier_constraint_row(v,waves,derivative)
    return result/len(group)


def prior_jets(q,model,group,anchor_sum_gradient,phase=None,image_multiplicity=1.):
    q=np.asarray(q);phase=np.zeros(2) if phase is None else np.asarray(phase);energy=np.zeros(len(q));gradient=np.zeros_like(q)
    for transform in group:
        gap,g,_=model.periodic_splitting((q+phase)@transform.T-phase)
        gap0=model.periodic_splitting(phase[None]@transform.T-phase)[0][0]
        energy+=-.5*image_multiplicity*(gap-gap0)/len(group);gradient+=-.5*image_multiplicity*(g@transform)/len(group)
    # This tiny nonsymmetric term retains both measured anchor torques exactly.
    amplitude=anchor_sum_gradient/4 if len(group)>1 else 0.
    energy+=amplitude*np.sin(2*q).sum(axis=1)
    gradient+=2*amplitude*np.cos(2*q)
    return np.column_stack([energy,gradient/2])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('frozen','fourier_module','output'):p.add_argument(name,type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    if a.output.exists():raise FileExistsError('Retain every completed analysis; choose a fresh output path')
    raw=json.loads(a.frozen.read_text());data=raw['observations'];model=LocalAdiabaticPair.from_dict(raw['candidates'][48]['gap_model'])
    q=np.asarray([r['phases'] for r in data]);target=np.column_stack([(np.asarray([r['energy'] for r in data])-data[0]['energy'])*219474.6313705,np.asarray([r['gradient'] for r in data])*219474.6313705/2])
    if len(data)!=23 or any(r['purpose']!='fit' for r in data):raise ValueError('Only the 23 approved training geometries are permitted')
    spec=importlib.util.spec_from_file_location('architect_universal_torsions',a.fourier_module);owner=importlib.util.module_from_spec(spec);sys.modules[spec.name]=owner;spec.loader.exec_module(owner)
    identity=np.eye(2,dtype=int);swap=np.array([[0,-1],[-1,0]]);groups=[np.array([identity]),np.array([identity,swap])]
    orders=np.array([[0,0],[1,0],[0,1]]);x=np.repeat(2*q[1:],3,axis=0);o=np.tile(orders,(len(q)-1,1));weights=np.tile([1.,.3,.3],len(q)-1)
    near=np.linalg.norm((q-np.deg2rad([90.,90.]))/np.deg2rad([5.,5.]),axis=1)<=1.01
    remaining=set(range(1,len(q)));deletion=[]
    while remaining:
        first=min(remaining);equivalent={j for j in remaining if np.linalg.norm((q[j]-q[first]@swap.T+np.pi/2)%np.pi-np.pi/2)<1e-7};ids={first}|equivalent;remaining-=ids
        if any(near[j] for j in ids):continue
        deletion.append([3*(j-1)+k for j in sorted(ids) for k in range(3)])
    axis=np.linspace(-np.pi/2,np.pi/2,31,endpoint=False);grid=np.array([(x,y) for x in axis for y in axis]);grid_orders=np.zeros_like(grid,dtype=int)
    lengths=[(z,z) for z in (.3,.5,.7,1.,1.5,2.,3.)]+[(.35,.7),(.7,.35),(.5,1.),(1.,.5),(.7,1.4),(1.4,.7),(1.,2.),(2.,1.)]
    result=dict(host=socket.getfqdn(),protocol='dvr-sparse-analytic-fit.v1',source_sha256=hashlib.sha256(a.frozen.read_bytes()).hexdigest(),driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),new_electronic_jobs=0,external_control_values_read=False,training_points=23,selection='Minimum worst normalized grouped deletion error on background training geometries; energy 50 cm-1 and torque 250 cm-1/rad; require training gates and grid minimum >= -50 cm-1; complexity and regularization break ties',prior_geometries_excluded_from_background_deletion=np.where(near)[0].tolist(),deletion_groups=deletion,candidates=[],selected=None)
    best=None
    for group in groups:
        prior=prior_jets(q,model,group,float(2*target[0,1:].sum()));grid_prior=prior_jets(grid,model,group,float(2*target[0,1:].sum()))[:,0];residual=target-prior
        c=np.repeat(2*q[:1],2 if len(group)>1 else 3,axis=0);co=orders[:len(c)];cy=residual[0,:len(c)]
        for order in (2,3,4):
            waves=[(k,0) for k in range(1,order+1)]+[(0,k) for k in range(1,order+1)]+[(1,1),(1,-1)]
            C=fourier_rows(owner,c,co,waves,group);free=null_space(C)
            raw_design=fourier_rows(owner,x,o,waves,group)@free
            u,s,vh=np.linalg.svd(raw_design*weights[:,None],full_matrices=False);rank=int(sum(s>s[0]*1e-10));transform=free@vh[:rank].T/s[:rank];A=fourier_rows(owner,x,o,waves,group)@transform
            all_rows=fourier_rows(owner,np.repeat(2*q,3,axis=0),np.tile(orders,(len(q),1)),waves,group)@transform
            grid_rows=fourier_rows(owner,2*grid,grid_orders,waves,group)@transform
            for ell in lengths:
                for noise in (1e-6,1e-8,1e-10):
                    try:
                        field,beta,audit=fit_universal_periodic_kernel(x,o,residual[1:].ravel(),lengthscales=ell,group=group,weights=weights,trend_design=A,constraint_points=c,constraint_orders=co,constraint_values=cy,relative_noise=noise,deletion_groups=deletion)
                        prediction=np.column_stack([field.evaluate(2*q,d) for d in orders])+(all_rows@beta).reshape(-1,3)+prior
                        err=prediction-target;energy=float(abs(err[:,0]).max());gradient=float(2*abs(err[:,1:]).max());de=[]
                        for item in audit['deletion_groups']:
                            values=np.asarray(item['prediction_minus_observation']).reshape(-1,3);values[:,1:]*=2;de.append(values)
                        de=np.vstack(de);cv_e=float(abs(de[:,0]).max());cv_g=float(abs(de[:,1:]).max());score=max(cv_e/50,cv_g/250)
                        grid_e=grid_prior+grid_rows@beta+field.evaluate(2*grid);emin=float(grid_e.min());emax=float(grid_e.max());eligible=energy<=50 and gradient<=250 and emin>=-50 and audit['maximum_constraint_residual']<=1e-3
                        candidate=dict(index=len(result['candidates']),exchange_symmetry=len(group)>1,trend_order=order,lengthscales=ell,relative_noise=noise,trend_rank=rank,training_maximum_energy_error_cm=energy,training_maximum_gradient_error_cm_per_rad=gradient,deletion_maximum_energy_error_cm=cv_e,deletion_maximum_gradient_error_cm_per_rad=cv_g,deletion_score=score,grid_minimum_cm=emin,grid_maximum_cm=emax,eligible_training_and_shape=eligible,reference_constraint_residual=audit['maximum_constraint_residual'])
                        result['candidates'].append(candidate)
                        if eligible:
                            key=(score,rank,-noise)
                            if best is None or key<best[0]:
                                best=(key,dict(candidate=candidate,gap_model=model.to_dict(),group=group.tolist(),anchor_sum_gradient_cm_per_rad=float(2*target[0,1:].sum()),waves=waves,trend_coefficients_cm=(transform@beta).tolist(),kernel=field.to_dict(),background_deletion_errors_cm=de.tolist()))
                        print(candidate,flush=True)
                    except np.linalg.LinAlgError as error:
                        result['candidates'].append(dict(index=len(result['candidates']),exchange_symmetry=len(group)>1,trend_order=order,lengthscales=ell,relative_noise=noise,rejected_numerics=str(error)))
    result['selected']=None if best is None else best[1];result['status']='training-selected-awaiting-external-controls' if best else 'no-training-and-shape-eligible-model';result['completed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(result['status']);print(None if best is None else best[1]['candidate'])

if __name__=='__main__':main()
