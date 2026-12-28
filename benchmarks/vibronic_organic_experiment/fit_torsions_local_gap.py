"""Finite-source torsional interpolation with an analytic local gap prior.

The near-degenerate pair is learned from four new surrounding geometries,
not the original reserved center. A periodic Hermite kernel fits the smooth
residual. Every original reserved point remains outside every objective.
"""
from pathlib import Path
import argparse, hashlib, json, socket
import numpy as np
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_dvr.local_adiabatic_pair import fit_local_adiabatic_pair,PeriodicGapResidualSurface
from matrix_dvr.periodic_hermite_kernel import periodic_hermite_covariance,PeriodicHermiteKernelField,fit_periodic_hermite_kernel
from matrix_dvr.analytic_surface import validate_sample_plan,POLICY_SHA256
from fit_torsions import torsion_observation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('observations','proposal','local_proposal','jobs','output'):p.add_argument(name,type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    source=json.loads(a.observations.read_text());plan=json.loads(a.proposal.read_text());local=json.loads(a.local_proposal.read_text())
    approval=json.loads((a.local_proposal.parent/'approval.json').read_text())
    digest=hashlib.sha256(a.local_proposal.read_bytes()).hexdigest()
    if approval['status']!='approved' or approval['proposal_sha256']!=digest:raise ValueError('Exact approved finite local proposal required')
    data=source['states']['S1']['observations'].copy();local_data=[];pending=[];origin=np.deg2rad([90.,90.]);scales=np.deg2rad([5.,5.])
    known={Path(x['path']).name for x in data}
    for item in local['files']:
        folder=a.jobs/Path(item['file']).stem;status=folder/'execution.json'
        if not status.exists() or json.loads(status.read_text())['status']!='completed':pending.append(item['file']);continue
        path=folder/Path(item['file']).with_suffix('.fchk').name;phase=np.deg2rad(item['relative_angles_deg'])
        point=torsion_observation(path,phase.tolist(),'fit',plan)
        if path.name not in known:data.append(point)
        if np.linalg.norm((phase-origin)/scales)<=1.01:local_data.append(point)
    count=len(data)+len(source['states']['S0']['observations']);budget=local['total_electronic_budget_after_revision']
    validate_sample_plan(sample_count=count,sample_budget=budget)
    result={'host':socket.getfqdn(),'new_electronic_jobs':0,'protocol':'dvr-sparse-analytic-fit.v1','policy_sha256':POLICY_SHA256,'sample_count':count,'sample_budget':budget,'local_proposal_sha256':digest,'driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'pending':pending,'local_points':[x['path'] for x in local_data],'candidates':[],'selected':None}
    if len(local_data)!=4:
        result['status']='awaiting-four-local-force-records';a.output.write_text(json.dumps(result,indent=2)+'\n');print(result['status']);return
    local_q=np.asarray([x['phases'] for x in local_data]);local_g=np.asarray([x['gradient'] for x in local_data])*219474.6313705
    local_levels=[]
    for point in local_data:
        d=_read_fchk_blocks(Path(point['path']));n=int(d['ETran scalars'][0]);local_levels.append(np.asarray(d['ETran state values'])[:16*n].reshape(n,16)[:2,0])
    local_e=(np.asarray(local_levels)-data[0]['energy'])*219474.6313705
    q=np.asarray([x['phases'] for x in data]);y=np.column_stack([(np.asarray([x['energy'] for x in data])-data[0]['energy'])*219474.6313705,np.asarray([x['gradient'] for x in data])*219474.6313705])
    train=np.asarray([x['purpose']=='fit' for x in data]);fit_mask=train.copy();fit_mask[0]=False;orders=np.array([[0,0],[1,0],[0,1]])
    c=np.repeat(2*q[:1],3,axis=0);x=np.repeat(2*q[fit_mask],3,axis=0);o=np.tile(orders,(sum(fit_mask),1))
    cov=lambda *args:periodic_hermite_covariance(*args,reflection_even=False)
    accepted=[]
    for centroid in ('affine','diagonal','full'):
        model,audit=fit_local_adiabatic_pair(local_q,local_e,local_g,origin=origin,scales=scales,centroid_order=centroid)
        local_prediction=model.evaluate(origin);gap,gap_g,_=model.periodic_splitting(q)
        prior=np.column_stack([-.5*(gap-gap[0]),-.5*gap_g]);residual=y-prior;residual[:,1:]/=2
        for length in (.5,.7,1.,1.5,2.,3.):
            ell=np.array([length,length]);Kcc=cov(c,orders,c,orders,ell);coef=np.linalg.solve(Kcc,residual[0]);reference=PeriodicHermiteKernelField(c,orders,coef[:,None],ell,reflection_even=False)
            residual_values=residual[fit_mask].ravel()-cov(x,o,c,orders,ell)@coef
            correction,kaudit=fit_periodic_hermite_kernel(x,o,residual_values,lengthscales=ell,weights=np.tile([1.,.3,.3],sum(fit_mask)),constraint_points=c,constraint_orders=orders,relative_noise=1e-9,reflection_even=False)
            prediction=prior+np.column_stack([(reference.evaluate(2*q,d)+correction.evaluate(2*q,d))[:,0]*(1 if not sum(d) else 2) for d in orders])
            err=prediction-y;errors={}
            for purpose,mask in (('fit',train),('validation',~train)):
                errors[purpose]={'maximum_energy_error_cm':float(abs(err[mask,0]).max()),'maximum_gradient_error_cm_per_rad':float(abs(err[mask,1:]).max())}
            qualified=(not pending and audit['nonlinear_jacobian_rank']==6
                and audit['training_maximum_energy_error']<=50 and audit['training_maximum_gradient_error']<=250
                and all(v['maximum_energy_error_cm']<=50 and v['maximum_gradient_error_cm_per_rad']<=250 for v in errors.values()))
            candidate={'centroid_order':centroid,'lengthscale':length,'local_fit_audit':audit,'kernel_fit_audit':kaudit,'errors':errors,'qualified':qualified,'local_center_prediction_cm':float(local_prediction[0]),'local_center_gradient_cm_per_rad':local_prediction[1].tolist()}
            result['candidates'].append(candidate);print(centroid,length,errors,qualified,flush=True)
            if qualified:
                accepted.append((audit['centroid_parameters'],-length,candidate,model,reference,correction,float(gap[0])))
    if accepted:
        _,_,candidate,model,reference,correction,gap_ref=min(accepted,key=lambda r:r[:2])
        surface=PeriodicGapResidualSurface(model,gap_ref,reference,correction)
        result.update(status='qualified',selected=candidate,model=surface.to_dict(),observations=data)
    else:result['status']='awaiting-completed-budget' if pending else 'fit-validation-not-passed'
    a.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
