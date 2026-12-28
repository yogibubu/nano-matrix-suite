"""Fit the finite, directly measured constrained-minimum electronic source.

Only training sources enter either fit. Two new mixed electronic holdouts
are evaluated after construction. Full parent reference jets are hard anchors.
Residual near-stationarity is reported separately; its quadratic correction
is explicit and never overwrites the acquired source files.
"""
from pathlib import Path
import os,sys,json,itertools,hashlib
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT))
import run_normal_parent_active as base
from matrix_dvr.periodic_fields import fit_periodic_vector_field,PeriodicVectorField
from matrix_dvr.response_bath import PeriodicResponseQuadraticBath,AdditivePeriodicResponseField
from matrix_dvr.damped_periodic import fit_damped_periodic_surface
from matrix_dvr.periodic_surface_correction import HermiteCorrectedPeriodicSurface
from matrix_dvr.periodic_hermite import derivative_orders
from matrix_dvr.analytic_fit_policy import validate_sample_plan
from matrix_gaussian import read_gaussian_fchk
from matrix_dvr.periodic_shepard import PeriodicShepardHermiteField
from matrix_dvr.hermite_local import estimate_local_second_jets


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Remote measured-field fit only')
    source=Path(os.environ['IA_RELAXED_SOURCE']);out=source/'measured_field_fit';out.mkdir(exist_ok=True)
    plan=json.loads((source/'acquisition_plan.json').read_text());native=ROOT/'physical_mean_bath/full_minimum_reference_eckart.npz';ref=np.load(native)
    meta=json.loads((ROOT/'eckart_physical_mean_bath/coordinates.json').read_text());parity=np.array(meta['bath_parity']);order=np.array(meta['bath_order'])
    chart=base.RetainedBathInternalTreeChart.from_dict(json.loads((ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()));path=chart.path
    validate_sample_plan(sample_count=len(plan['points']),sample_budget=plan['total_points'])
    Eref=float(read_gaussian_fchk(ROOT/'reference.fchk').total_energy_hartree)
    cm=219474.6313632;eye=np.eye(4,dtype=int);q=[];energies=[];gradients=[];hessians=[];response=[];response1=[];Hb=[];held=[];polish=[]
    for point in plan['points']:
        z=np.load(source/'transported'/(point['id']+'.npz'));g=z['gradient_cm'];H=z['hessian_cm'];step=z['quadratic_stationarity_displacement']
        q.append(z['q_radian']);energies.append((float(z['energy_hartree'])-Eref)*cm+.5*g[4:]@step)
        gradients.append(g[:4]+H[:4,4:]@step);hessians.append(z['minimum_hessian_cm'])
        response.append(z['bath_response']+step);response1.append(z['bath_response_first']);Hb.append(H[4:,4:]);held.append(point['role']=='held_out')
        polish.append(dict(id=point['id'],energy_change_cm=float(.5*g[4:]@step),
            maximum_coordinate_change_native=float(abs(step).max()),correction='Explicit local quadratic stationary reduction'))
    q=np.array(q);E=np.array(energies);G=np.array(gradients);H=np.array(hessians);b=np.array(response);b1=np.array(response1);Hb=np.array(Hb);held=np.array(held)
    old=np.load(ROOT/'relaxed_response_refinement/old_minimum_source.npz');oldb=np.load(ROOT/'relaxed_response_refinement/old_relaxed_response_jets.npz');pathsrc=np.load(ROOT/'relaxed_response_refinement/sources.npz')
    training=~held;fitq=np.vstack([old['q'],q[training]]);fitE=np.r_[old['energy'],E[training]];fitG=np.vstack([old['gradient'],G[training]]);fitH=np.concatenate([old['hessian'],H[training]])
    pairs=[(i,j) for i in range(4) for j in range(i,4)];orders=derivative_orders(4)
    Y=np.array([fitE,*fitG.T,*[fitH[:,i,j] for i,j in pairs]])
    physical_scales=np.array([.35,.35,.35,1.5])
    from math import factorial
    jet_weights=[float(np.prod(physical_scales**a)/np.prod([factorial(k) for k in a])) for a in orders]
    scalar_powers=np.array([p for p in itertools.product(range(7),repeat=4) if sum(p) in (4,6)])
    fitted,audit=fit_damped_periodic_surface(fitq,Y,ref['reference_H'],powers=scalar_powers,feature_scales=physical_scales,
        tail_lengths_radian=[.8,.8,.8,2.],orders=orders,derivative_weights=jet_weights,relative_ridge=1e-5,envelope_power=4)
    quartics=[];quartic_correction=[]
    for index,power in enumerate(scalar_powers):
        if sum(power)!=4:continue
        axes=tuple(np.repeat(np.arange(4),power));normalization=np.prod([factorial(int(k)) for k in power])
        predicted=fitted.baseline.evaluate(np.zeros((1,4)),power,allow_extrapolation=True)[0]+fitted.coefficients[index]*normalization/np.prod(physical_scales**power)
        quartics.append(power);quartic_correction.append((ref['minimum_fourth_cm'][axes]-predicted)/normalization)
    reference_correction=PeriodicVectorField(np.array(quartics),np.array(quartic_correction)[:,None],np.ones(4),np.full(4,.1),2,False)
    minimum=HermiteCorrectedPeriodicSurface(fitted,reference_correction)
    residualE=fitE-minimum.evaluate(fitq,allow_extrapolation=True)
    residualG=fitG-np.stack([minimum.evaluate(fitq,a,allow_extrapolation=True) for a in eye],axis=-1)
    residualH=fitH-np.array([[minimum.evaluate(fitq,a+c,allow_extrapolation=True) for c in eye] for a in eye]).transpose(2,0,1)
    residualE[0]=0.;residualG[0]=0.;residualH[0]=0.
    scalar_nodes=np.vstack([fitq,-fitq[1:]])
    scalar_field=PeriodicShepardHermiteField(scalar_nodes,np.r_[residualE,residualE[1:]][:,None],
        np.concatenate([residualG,-residualG[1:]])[:,None,:],
        np.concatenate([residualH,residualH[1:]])[:,None,:,:],np.array([.5,.5,.5,1.]),3)
    minimum=HermiteCorrectedPeriodicSurface(minimum,scalar_field)
    (out/'minimum.json').write_text(json.dumps(minimum.to_dict(),indent=2)+'\n')
    # Real old path values remain observations. Missing path derivatives are
    # masked, rather than replaced by predictions or numerical zeros.
    rq=np.vstack([oldb['q'],q[training],pathsrc['old_q']]);nb=len(rq)
    rb=np.vstack([oldb['response'],b[training],pathsrc['old_target']]);r1=np.zeros((nb,17,4));r1[:len(oldb['q'])]=oldb['response_first'];r1[len(oldb['q']):len(fitq)]=b1[training]
    targets=np.array([rb,*r1.transpose(2,0,1)]);mask=np.ones((5,nb),bool);mask[1:,len(fitq):]=False
    ap=list(eye);ac=list(ref['reference_response_first'].T)
    for i,j in pairs:ap.append(eye[i]+eye[j]);ac.append(ref['reference_response_second'][:,i,j]*(.5 if i==j else 1.))
    powers=[p for p in itertools.product(range(7),repeat=4)
        if 3<=sum(p)<=6 and sum(p[:3])<=3 and np.count_nonzero(p[:3])<=2 and p[3]<=2]
    powers.extend((0,0,0,k) for k in range(3,9))
    mean,mean_audit=fit_periodic_vector_field(rq,targets,orders=[np.zeros(4,int),*eye],powers=powers,
        scales=[.35,.35,.35,1.5],tail_lengths_radian=[.6,.6,.6,1.5],anchor_powers=ap,anchor_coefficients=ac,
        component_parity=parity,relative_ridge=.001,derivative_weights=[1.,*physical_scales],envelope_power=4,observation_mask=mask)
    measured_b=np.vstack([oldb['response'],b[training]])
    measured_b1=np.concatenate([oldb['response_first'],b1[training]])
    db=measured_b-mean.evaluate(fitq)
    db1=measured_b1-np.stack([mean.evaluate(fitq,a) for a in eye],axis=-1)
    db[0]=0.;db1[0]=0.
    mean_nodes=np.vstack([fitq,-fitq[1:]])
    reflected_b=np.vstack([measured_b,measured_b[1:]*parity])
    reflected_b1=np.concatenate([measured_b1,-measured_b1[1:]*parity[None,:,None]])
    estimated_b2,curvature_audit=estimate_local_second_jets(mean_nodes,reflected_b,reflected_b1,lengthscales=[.5,.5,.5,1.])
    baseline_b2=np.array([[mean.evaluate(fitq,a+c) for c in eye] for a in eye]).transpose(2,3,0,1)
    db2=estimated_b2[:len(fitq)]-baseline_b2;db2[0]=0.
    mean_field=PeriodicShepardHermiteField(mean_nodes,np.vstack([db,db[1:]*parity]),
        np.concatenate([db1,-db1[1:]*parity[None,:,None]]),
        np.concatenate([db2,db2[1:]*parity[None,:,None,None]]),np.array([.5,.5,.5,1.]),3)
    mean=AdditivePeriodicResponseField((mean,mean_field))
    L=np.linalg.cholesky(ref['reference_H_full'][4:,4:]);Li=np.linalg.inv(L);tri=np.tril_indices(17);hp=parity[tri[0]]*parity[tri[1]]
    curvatures=np.concatenate([oldb['hessian'],Hb[training]]);logs=[]
    for h in curvatures:
        eigen,U=np.linalg.eigh(Li@h@Li.T)
        if eigen.min()<=0:raise ValueError('Measured transverse curvature unstable')
        logs.append(((U*np.log(eigen))@U.T)[tri])
    logs=np.array(logs);logs[0]=0.
    A1=np.einsum('ab,bci,dc->adi',Li,ref['reference_Hbb_first'],Li);A2=np.einsum('ab,bcij,dc->adij',Li,ref['reference_Hbb_second'],Li)
    for i in range(4):
        for j in range(4):A2[:,:,i,j]-=.5*(A1[:,:,i]@A1[:,:,j]+A1[:,:,j]@A1[:,:,i])
    hap=list(eye);hac=list(A1[tri].T)
    for i,j in pairs:hap.append(eye[i]+eye[j]);hac.append(A2[tri[0],tri[1],i,j]*(.5 if i==j else 1.))
    # Only axis/water interactions are independently measured away from the
    # origin. Do not fit unidentified high-order intrinsic cross terms.
    matrix_powers=[(0,0,0,k) for k in (2,3,4)]
    for i in range(3):
        for intrinsic,water in ((1,1),(1,2),(2,0),(2,1)):
            power=np.zeros(4,int);power[i]=intrinsic;power[3]=water;matrix_powers.append(tuple(power))
    matrix,matrix_audit=fit_periodic_vector_field(fitq,logs[None],orders=[np.zeros(4,int)],powers=matrix_powers,
        scales=[.35,.35,.35,1.5],tail_lengths_radian=[.6,.6,.6,1.5],anchor_powers=eye,anchor_coefficients=A1[tri].T,
        component_parity=hp,relative_ridge=1e-4,derivative_weights=[1.],envelope_power=4)
    correction_powers=[];correction_coefficients=[]
    for i,j in pairs:
        power=eye[i]+eye[j];delta=A2[tri[0],tri[1],i,j]-matrix.evaluate(np.zeros((1,4)),power)[0]
        correction_powers.append(power);correction_coefficients.append(delta*(.5 if i==j else 1.))
    local_reference=PeriodicVectorField(np.array(correction_powers),np.array(correction_coefficients),np.ones(4),np.full(4,.1),2,False)
    matrix=AdditivePeriodicResponseField((matrix,local_reference))
    log_residual=logs-matrix.evaluate(fitq);log_residual[0]=0.
    matrix_nodes=np.vstack([fitq,-fitq[1:]])
    matrix_correction=PeriodicShepardHermiteField(matrix_nodes,
        np.vstack([log_residual,log_residual[1:]*hp]),np.zeros((len(matrix_nodes),len(hp),4)),
        np.zeros((len(matrix_nodes),len(hp),4,4)),np.array([.5,.5,.5,1.]),3)
    matrix=AdditivePeriodicResponseField((matrix,matrix_correction))
    model=PeriodicResponseQuadraticBath(L,mean,matrix);(out/'bath.json').write_text(json.dumps(model.to_dict(),indent=2)+'\n')
    prediction=model.evaluate(q[held],derivatives=False);mean_error=prediction['response']-b[held]
    cartesian_errors=[]
    for point,target,pred in zip(q[held],b[held],prediction['response']):
        natural=path.reference_values.copy();natural[path.active_indices]+=point
        natural[order]+=path.path_field.evaluate(point[None])[0,np.array([np.flatnonzero(path.bath_indices==j)[0] for j in order])]
        a=natural.copy();a[order]+=target;c=natural.copy();c[order]+=pred
        xa=path.tree.geometry(a);xc=path.tree.geometry(c);u,_,vt=np.linalg.svd((xc-xc.mean(0)).T@(xa-xa.mean(0)));R=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
        cartesian_errors.append(float(np.max(np.linalg.norm((xc-xc.mean(0))@R-(xa-xa.mean(0)),axis=1))))
    grid=np.array(np.meshgrid(*([np.radians([-45,-25,-15,0,15,25,45])]*3+[np.linspace(-np.pi,np.pi,73)]),indexing='ij')).reshape(4,-1).T
    grid_energy=minimum.evaluate(grid,allow_extrapolation=True);minimum_index=int(np.argmin(grid_energy))
    report=dict(new_measured_minimum_held_energy_errors_cm=(minimum.evaluate(q[held],allow_extrapolation=True)-E[held]).tolist(),
        minimum_training_energy_RMS_cm=float(np.sqrt(np.mean((minimum.evaluate(fitq,allow_extrapolation=True)-fitE)**2))),
        held_response_max_error_native=float(abs(mean_error).max()),held_geometry_max_atom_errors_angstrom=cartesian_errors,
        held_Hessian_relative_errors=[float(np.linalg.norm(a-c)/np.linalg.norm(c)) for a,c in zip(prediction['hessian'],Hb[held])],
        broad_grid_minimum_cm=float(grid_energy[minimum_index]),broad_grid_minimum_angles_degrees=np.degrees(grid[minimum_index]).tolist(),
        scalar_fit=audit,response_fit=mean_audit,matrix_fit=matrix_audit,missing_response_second_jets=curvature_audit,stationarity_reduction=polish,
        reference='Unchanged planar parent; complete native F2/F3/F4 anchors',
        heldouts_used_for_training=False,final_DeltaVib_ready=False,
        acquisition_plan_sha256=hashlib.sha256((source/'acquisition_plan.json').read_bytes()).hexdigest())
    base.save(out/'fit_audit.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
