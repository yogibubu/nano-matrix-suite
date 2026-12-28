"""Global smooth E/G/H residual fit with exact planar jets and grouped CV."""
from pathlib import Path
from math import factorial
import itertools, json, os, sys
import numpy as np
from scipy.linalg import cho_factor, cho_solve

ROOT = Path(os.environ['IA_CAMPAIGN_ROOT']); sys.path.insert(0, str(ROOT))
import run_normal_parent_active as base
import matrix_dvr
matrix_dvr.__path__.insert(0, str(ROOT/'runtime_constrained/matrix_dvr'))
from matrix_dvr.damped_periodic import fit_damped_periodic_surface
from matrix_dvr.periodic_hermite import derivative_orders
from matrix_dvr.periodic_surface_correction import HermiteCorrectedPeriodicSurface
from matrix_dvr.periodic_fields import PeriodicVectorField
from matrix_dvr.periodic_hermite_kernel import periodic_hermite_covariance, fit_periodic_hermite_kernel, KernelCorrectedPeriodicSurface
from matrix_gaussian import read_gaussian_fchk


def main():
    if os.uname().nodename not in ('oracle.sns.it', 'Mac.homenet.telecomitalia.it'):
        raise RuntimeError('Remote scientific fitting only')
    src = Path(os.environ['IA_RELAXED_SOURCE']); out = src/'kernel_LAM_refit'; out.mkdir(exist_ok=True)
    plan = json.loads((src/'acquisition_plan.json').read_text())
    ref = np.load(ROOT/'physical_mean_bath/full_minimum_reference_eckart.npz')
    E0 = float(read_gaussian_fchk(ROOT/'reference.fchk').total_energy_hartree)
    q, E, G, H, held = [], [], [], [], []
    for point in plan['points']:
        z = np.load(src/'transported'/(point['id']+'.npz')); step = z['quadratic_stationarity_displacement']
        q.append(z['q_radian']); E.append((float(z['energy_hartree'])-E0)*219474.6313632+.5*z['gradient_cm'][4:]@step)
        G.append(z['gradient_cm'][:4]+z['hessian_cm'][:4,4:]@step)
        H.append(z['minimum_hessian_cm']); held.append(point['role']=='held_out')
    q, E, G, H, held = map(np.array, (q, E, G, H, held))
    old = np.load(ROOT/'relaxed_response_refinement/old_minimum_source.npz')
    tq = np.vstack([old['q'], q[~held]]); te = np.r_[old['energy'], E[~held]]
    tg = np.vstack([old['gradient'], G[~held]]); th = np.concatenate([old['hessian'], H[~held]])
    pairs = [(i,j) for i in range(4) for j in range(i,4)]; orders = np.array(derivative_orders(4))
    y = np.array([te, *tg.T, *[th[:,i,j] for i,j in pairs]])
    validation = np.array([E[held], *G[held].T, *[H[held,i,j] for i,j in pairs]])
    scales = np.array([.35,.35,.35,1.5])
    weights = np.array([np.prod(scales**a)/np.prod([factorial(int(k)) for k in a]) for a in orders])
    powers = np.array([p for p in itertools.product(range(7),repeat=4) if sum(p) in (4,6)])
    quartics = [p for p in powers if sum(p)==4]
    constraints = np.array([np.zeros(4,int), *orders[5:], *quartics])
    zeros = np.zeros((len(constraints),4))
    def reference_fit(mask):
        fit, _ = fit_damped_periodic_surface(tq[mask], y[:,mask], ref['reference_H'], powers=powers,
            feature_scales=scales, tail_lengths_radian=[.8,.8,.8,2.],orders=orders,
            derivative_weights=weights,relative_ridge=1e-5,envelope_power=4)
        coeff=[]
        for p in quartics:
            indices=tuple(np.repeat(np.arange(4),p)); norm=np.prod([factorial(int(k)) for k in p])
            index=np.flatnonzero(np.all(powers==p,axis=1))[0]
            value=fit.baseline.evaluate(np.zeros((1,4)),p,allow_extrapolation=True)[0]+fit.coefficients[index]*norm/np.prod(scales**p)
            coeff.append((ref['minimum_fourth_cm'][indices]-value)/norm)
        anchor=PeriodicVectorField(np.array(quartics),np.array(coeff)[:,None],np.ones(4),np.full(4,.1),2,False)
        return HermiteCorrectedPeriodicSurface(fit,anchor)
    def jets(surface, points):
        return np.array([surface.evaluate(points,a,allow_extrapolation=True) for a in orders])
    whole=reference_fit(np.ones(len(tq),bool)); prior=jets(whole,tq)
    x=np.tile(tq,(len(orders),1)); a=np.repeat(orders,len(tq),axis=0); w=np.repeat(weights,len(tq))
    target=(y-prior).ravel(); groups=[]; baseline_groups=[]
    for i in range(len(tq)):
        if np.linalg.norm(tq[i])<1e-8 or any(i in group for group in groups):continue
        group=[j for j in range(len(tq)) if min(np.linalg.norm(tq[j]-tq[i]),np.linalg.norm(tq[j]+tq[i]))<2e-5]
        groups.append(group);mask=np.ones(len(tq),bool);mask[group]=False
        prior_i=jets(reference_fit(mask),tq)
        indices=np.array([k*len(tq)+j for k in range(len(orders)) for j in group])
        baseline_groups.append((indices,(y-prior_i).ravel()))
    grid=np.array(np.meshgrid(*([np.radians([-45,-25,0,25,45])]*3+[np.linspace(-np.pi,np.pi,49)]),indexing='ij')).reshape(4,-1).T
    candidates=[]
    for scale_factor in (.8,1.,1.3):
        lengths=np.array([.5,.5,.5,1.])*scale_factor
        cw=np.array([np.prod(lengths**o)/np.sqrt(np.prod([factorial(int(k)) for k in o])) for o in constraints])
        Kcc=periodic_hermite_covariance(zeros,constraints,zeros,constraints,lengths)*cw[:,None]*cw[None]
        cc=cho_factor((Kcc+Kcc.T)/2,lower=True)
        Kxc=periodic_hermite_covariance(x,a,zeros,constraints,lengths)*w[:,None]*cw[None]
        K=periodic_hermite_covariance(x,a,x,a,lengths)*w[:,None]*w[None]-Kxc@cho_solve(cc,Kxc.T);K=(K+K.T)/2
        for noise in (1e-8,1e-6):
            absolute=noise*max(1.,float(np.diag(K).max()));cv=[]
            for indices, residual in baseline_groups:
                keep=np.ones(len(x),bool);keep[indices]=False
                alpha=cho_solve(cho_factor(K[np.ix_(keep,keep)]+absolute*np.eye(keep.sum()),lower=True),residual[keep]*w[keep])
                cv.extend(K[np.ix_(indices,keep)]@alpha-residual[indices]*w[indices])
            field,audit=fit_periodic_hermite_kernel(x,a,target,lengthscales=lengths,weights=w,
                constraint_points=zeros,constraint_orders=constraints,relative_noise=noise)
            surface=KernelCorrectedPeriodicSurface(whole,field)
            prediction=jets(surface,q[held]);energy=np.concatenate([surface.evaluate(grid[i:i+250],allow_extrapolation=True) for i in range(0,len(grid),250)])
            name=f'scale{scale_factor:g}_noise{noise:g}';folder=out/name;folder.mkdir(exist_ok=True)
            base.save(folder/'minimum.json',surface.to_dict())
            row=dict(name=name,lengthscales=lengths,relative_noise=noise,
                grouped_training_CV_RMS_cm=float(np.sqrt(np.mean(np.array(cv)**2))),
                validation_energy_errors_cm=prediction[0]-validation[0],
                validation_gradient_errors_cm_per_rad=(prediction[1:5]-validation[1:5]).T,
                validation_Hessian_component_errors_cm_per_rad2=(prediction[5:]-validation[5:]).T,
                broad_analytic_grid_minimum_cm=float(energy.min()),
                tail_control_pass=bool(energy.min()>=te.min()-20.),fit=audit,minimum_file=str(folder/'minimum.json'))
            base.save(folder/'audit.json',row);candidates.append(row);print(json.dumps(row,default=lambda z:z.tolist()),flush=True)
    eligible=[r for r in candidates if r['tail_control_pass'] and r['fit']['maximum_reference_constraint_residual']<.01]
    selected=min(eligible,key=lambda r:r['grouped_training_CV_RMS_cm']) if eligible else None
    if selected:base.save(out/'minimum.json',json.loads(Path(selected['minimum_file']).read_text()))
    base.save(out/'selection.json',dict(candidates=candidates,selected=selected,new_QM=0,
        validation_points_used_for_training_or_selection=False,reused_validation_is_new_blind_validation=False,
        selection='Grouped full-estimator training cross validation; reference E/H/F4 constraints; analytic tail control'))


if __name__=='__main__':main()
