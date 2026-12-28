"""Freeze S1 interpolants and forecasts before acquiring independent controls."""
from pathlib import Path
import argparse, copy, datetime, hashlib, json, socket
import numpy as np
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_dvr.local_adiabatic_pair import fit_local_adiabatic_pair
from matrix_dvr.periodic_hermite_kernel import periodic_hermite_covariance as cov, PeriodicHermiteKernelField as Field, fit_periodic_hermite_kernel as fit_kernel


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('observations','proposal','jobs','output'):p.add_argument(key,type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    if a.output.exists():raise FileExistsError('Frozen artifact must not be overwritten')
    plan=json.loads(a.proposal.read_text());approval=json.loads((a.proposal.parent/'approval.json').read_text())
    digest=hashlib.sha256(a.proposal.read_bytes()).hexdigest()
    if approval['status']!='approved' or approval['proposal_sha256']!=digest:raise ValueError('Exact approved revision required')
    for item in plan['files']:
        if (a.jobs/Path(item['file']).stem/'execution.json').exists():raise RuntimeError('Freeze must precede control acquisition')
    data=copy.deepcopy(json.loads(a.observations.read_text())['states']['S1']['observations'])
    promoted=set()
    for row in data:
        name=Path(row['path']).with_suffix('.gjf').name
        row['original_purpose']=row['purpose']
        if name in plan['promote_reserved_files']:
            row['purpose']='fit';promoted.add(name)
    if promoted!=set(plan['promote_reserved_files']) or len(data)!=23 or any(r['purpose']!='fit' for r in data):raise ValueError('Expected exactly 23 explicitly approved training records')
    q=np.asarray([r['phases'] for r in data]);newq=np.deg2rad([r['relative_angles_deg'] for r in plan['files']]);allq=np.vstack([q,newq]);unit=219474.6313705
    target=np.column_stack([(np.asarray([r['energy'] for r in data])-data[0]['energy'])*unit,np.asarray([r['gradient'] for r in data])*unit])
    origin=np.deg2rad([90.,90.]);scales=np.deg2rad([5.,5.]);near=np.linalg.norm((q-origin)/scales,axis=1)<=1.01
    levels=[]
    for row in np.asarray(data,dtype=object)[near]:
        blocks=_read_fchk_blocks(Path(row['path']));n=int(blocks['ETran scalars'][0]);levels.append(np.asarray(blocks['ETran state values'])[:16*n].reshape(n,16)[:2,0])
    local_e=(np.asarray(levels)-data[0]['energy'])*unit
    priors=[('scalar',None,None)]
    for order in ('affine','diagonal','full'):
        model,audit=fit_local_adiabatic_pair(q[near],local_e,target[near,1:],origin=origin,scales=scales,centroid_order=order,fixed_minimum_gap=.1)
        priors.append((order,model,audit))
    result=dict(schema='matrix.benchmark.frozen_torsion_controls.v1',host=socket.getfqdn(),frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),proposal_sha256=digest,driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),observations=data,controls=plan['files'],energy_gate_cm=50.,gradient_gate_cm_per_rad=250.,selection_rule='Among models passing training and all independent controls, prefer scalar, then lower centroid order, then largest kernel lengthscale, then largest noise; require subsequent landscape audit',candidates=[])
    orders=np.array([[0,0],[1,0],[0,1]]);c=np.repeat(2*q[:1],3,axis=0);x=np.repeat(2*q[1:],3,axis=0);o=np.tile(orders,(len(q)-1,1))
    for label,model,audit in priors:
        prior=np.zeros((len(allq),3));gapref=None
        if model is not None:
            gap,g,_=model.periodic_splitting(allq);gapref=float(gap[0]);prior=np.column_stack([-.5*(gap-gapref),-.5*g])
        residual=target-prior[:len(q)];residual[:,1:]/=2
        for length in (.3,.5,.7,1.,1.5,2.,3.):
            ell=np.array([length,length]);K=cov(c,orders,c,orders,ell,reflection_even=False);coef=np.linalg.solve(K,residual[0]);reference=Field(c,orders,coef[:,None],ell,reflection_even=False)
            rhs=residual[1:].ravel()-cov(x,o,c,orders,ell,reflection_even=False)@coef
            for noise in (1e-8,1e-10,1e-12):
                correction,kaudit=fit_kernel(x,o,rhs,lengthscales=ell,weights=np.tile([1.,.3,.3],len(q)-1),constraint_points=c,constraint_orders=orders,relative_noise=noise,reflection_even=False)
                pred=prior+np.column_stack([(reference.evaluate(2*allq,d)+correction.evaluate(2*allq,d))[:,0]*(1 if not sum(d) else 2) for d in orders]);err=pred[:len(q)]-target
                e=float(abs(err[:,0]).max());g=float(abs(err[:,1:]).max())
                candidate=dict(family=label,lengthscale=length,relative_noise=noise,training_maximum_energy_error_cm=e,training_maximum_gradient_error_cm_per_rad=g,training_passed=e<=50 and g<=250,local_fit_audit=audit,kernel_fit_audit=kaudit,gap_model=None if model is None else model.to_dict(),reference_gap=gapref,residual_reference=reference.to_dict(),residual_correction=correction.to_dict(),forecast_energy_gradient_cm=pred[len(q):].tolist())
                result['candidates'].append(candidate)
                print(label,length,noise,e,g,flush=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print('FROZEN',hashlib.sha256(a.output.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':main()
