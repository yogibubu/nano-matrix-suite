"""Check a training-selected torsional model without changing its parameters."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,socket,sys
import numpy as np
from scipy.optimize import minimize
from matrix_dvr.local_adiabatic_pair import LocalAdiabaticPair
from matrix_dvr.universal_periodic_kernel import SymmetricPeriodicKernelField
from fit_torsions_universal import fourier_rows,prior_jets


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('fit','controls','fourier_module','output'):p.add_argument(key,type=Path)
    p.add_argument('--audit-minima',action='store_true');a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    fit=json.loads(a.fit.read_text());controls=json.loads(a.controls.read_text());selected=fit['selected']
    if selected is None:raise ValueError('A training-selected model is required')
    spec=importlib.util.spec_from_file_location('architect_universal_check',a.fourier_module);owner=importlib.util.module_from_spec(spec);sys.modules[spec.name]=owner;spec.loader.exec_module(owner)
    field=SymmetricPeriodicKernelField.from_dict(selected['kernel']);model=LocalAdiabaticPair.from_dict(selected['gap_model']);group=np.asarray(selected['group']);waves=selected['waves'];coeff=np.asarray(selected['trend_coefficients_cm']);orders=np.array([[0,0],[1,0],[0,1]]);phase=np.asarray(selected.get('phase_radian',[0.,0.]));multiplicity=selected.get('image_multiplicity',1.)
    def evaluate(q):
        q=np.asarray(q);scalar=q.ndim==1;pts=q.reshape(-1,2)
        values=prior_jets(pts,model,group,selected['anchor_sum_gradient_cm_per_rad'],phase,multiplicity)
        values+=np.column_stack([field.evaluate(2*(pts+phase),d) for d in orders])
        values+=(fourier_rows(owner,np.repeat(2*(pts+phase),3,axis=0),np.tile(orders,(len(pts),1)),waves,group)@coeff).reshape(-1,3)
        return (values[0,0],2*values[0,1:]) if scalar else (values[:,0],2*values[:,1:])
    def hessian(q):
        q=np.asarray(q).reshape(1,2);result=np.zeros((2,2))
        for transform in group:
            _,_,h=model.periodic_splitting((q+phase)@transform.T-phase);result+=-.5*multiplicity*(transform.T@h[0]@transform)/len(group)
        if len(group)>1:result+=np.diag(-selected['anchor_sum_gradient_cm_per_rad']*np.sin(2*q[0]))
        for j in range(2):
            for k in range(2):
                d=orders[j+1]+orders[k+1]
                result[j,k]+=4*(field.evaluate(2*(q+phase),d)[0]+(fourier_rows(owner,2*(q+phase),d[None],waves,group)@coeff)[0])
        return result
    reference=fit['source_sha256'];data=controls['observations'];q=np.asarray([r['phases'] for r in data]);ref_energy=controls.get('reference_energy_hartree')
    # Absolute energy zero is recovered from the immutable pre-acquisition source.
    frozen=json.loads((a.fit.parent/'torsion-frozen-44.json').read_text())
    if hashlib.sha256((a.fit.parent/'torsion-frozen-44.json').read_bytes()).hexdigest()!=reference:raise ValueError('Training source changed')
    ref_energy=frozen['observations'][0]['energy'];target=np.column_stack([(np.asarray([r['energy'] for r in data])-ref_energy)*219474.6313705,np.asarray([r['gradient'] for r in data])*219474.6313705])
    e,g=evaluate(q);prediction=np.column_stack([e,g]);err=prediction-target;maxe=float(abs(err[:,0]).max());maxg=float(abs(err[:,1:]).max())
    result=dict(host=socket.getfqdn(),fit_sha256=hashlib.sha256(a.fit.read_bytes()).hexdigest(),controls_sha256=hashlib.sha256(a.controls.read_bytes()).hexdigest(),selection_read_controls=False,post_validation_method_development=True,parameters_refitted_in_this_check=False,selected=selected['candidate'],control_angles_degree=np.rad2deg(q).tolist(),predicted_energy_gradient_cm=prediction.tolist(),errors_energy_gradient_cm=err.tolist(),maximum_energy_error_cm=maxe,maximum_gradient_error_cm_per_rad=maxg,qualified_energy_gradient=maxe<=50 and maxg<=250,new_electronic_jobs=0)
    axis=np.linspace(-np.pi/2,np.pi/2,81,endpoint=False);grid=np.array([(x,y) for x in axis for y in axis]);ge,_=evaluate(grid);result['grid_minimum_cm']=float(ge.min());result['grid_maximum_cm']=float(ge.max())
    result['periodicity_error_cm']=float(abs(evaluate(grid[::200]+[np.pi,0])[0]-ge[::200]).max())
    # Direct differential consistency diagnostic at actual control geometries.
    eps=1e-5;fd=np.column_stack([(evaluate(q+eps*np.eye(2)[j])[0]-evaluate(q-eps*np.eye(2)[j])[0])/(2*eps) for j in range(2)])
    result['analytic_gradient_difference_from_centered_energy_difference_cm_per_rad']=float(abs(fd-g).max())
    if a.audit_minima:
        minima=[]
        for x in np.linspace(-np.pi/2,np.pi/2,9,endpoint=False):
            for y in np.linspace(-np.pi/2,np.pi/2,9,endpoint=False):
                opt=minimize(evaluate,[x,y],jac=True,method='BFGS',options=dict(gtol=1e-5,maxiter=300));v=(opt.x+np.pi/2)%np.pi-np.pi/2;ve,vg=evaluate(v);eig=np.linalg.eigvalsh(hessian(v))
                if np.linalg.norm(vg)>1e-2 or eig.min()<=0:continue
                if any(np.linalg.norm((v-np.asarray(m['relative_angles_radian'])+np.pi/2)%np.pi-np.pi/2)<1e-4 for m in minima):continue
                minima.append(dict(relative_angles_radian=v.tolist(),energy_cm=float(ve),curvature_eigenvalues_cm_per_rad2=eig.tolist()))
        result['minima']=sorted(minima,key=lambda r:r['energy_cm'])
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
