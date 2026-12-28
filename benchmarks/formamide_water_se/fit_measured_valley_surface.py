"""Fit an explicit angular valley with independently measured transverse jets."""
from pathlib import Path
import os,sys,json,numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT))
import run_normal_parent_active as base
from matrix_dvr.periodic_fields import PeriodicVectorField,PeriodicQuadraticBath
from matrix_dvr.periodic_shepard import PeriodicShepardHermiteField
from matrix_dvr.periodic_valley import PeriodicValleySurface
from matrix_dvr.periodic_hermite import derivative_orders


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote analytic fit only')
    out=ROOT/'relaxed_response_refinement';old=np.load(out/'old_minimum_source.npz');data=np.load(out/'response_sources.npz')
    source=np.load(ROOT/'physical_mean_bath/final_source_minimum_eckart/source_minimum.npz')
    actual=np.load(ROOT/'global_angular_chart/moving_path_source.npz')
    bath=base.PeriodicQuadraticBath.from_dict(json.loads((out/'response_measured_mixed_jets.json').read_text()))
    fields=bath.evaluate(source['q'],second=True)
    fit_energy=(actual['energy_hartree']-actual['energy_hartree'][0])*219474.6313632+fields['energy_lowering']
    fit_gradient=actual['gradient_hartree'][:,:4]*219474.6313632+fields['energy_lowering_first']
    fit_hessian=actual['hessian_hartree'][:,:4,:4]*219474.6313632+fields['energy_lowering_second']
    Href=np.load(ROOT/'physical_mean_bath/full_minimum_reference_eckart.npz')['reference_H']
    S=old['hessian'].copy();S[0]=Href;K=S[:,:3,:3]
    if np.linalg.eigvalsh(K).min()<=0:raise ValueError('Unstable measured transverse valley')
    slope=np.array([-np.linalg.solve(a,b) for a,b in zip(K,S[:,:3,3])])
    # Three transverse quadratic curvatures are represented by a positive
    # matrix-log profile. The origin value and reflection symmetry are exact.
    L=np.linalg.cholesky(K[0]);Li=np.linalg.inv(L);values=[];tri=np.tril_indices(3)
    scaledK=K/np.cos(old['q'][:,:3])[:,:,None]/np.cos(old['q'][:,:3])[:,None,:]
    for a in scaledK:
        e,V=np.linalg.eigh(Li@a@Li.T);values.append(((V*np.log(e))@V.T)[tri])
    values=np.array(values);values[0]=0.
    w=np.r_[old['q'][:,3],-old['q'][1:,3]];values=np.vstack([values,values[1:]])
    indices=np.argsort(w);spline=CubicSpline(w[indices],values[indices],axis=0)
    A1=spline(w,1);A1[0]=0.;A2=spline(w,2)
    matrix=PeriodicShepardHermiteField(w[:,None],values,A1[:,:,None],A2[:,:,None,None],np.array([.7]),3)
    zero=PeriodicVectorField(np.zeros((1,1),int),np.zeros((1,3)),np.ones(1),np.ones(1),1)
    curvature=PeriodicQuadraticBath(L,zero,matrix)
    # The fully relaxed centre and its mixed-Hessian response are separate
    # from the positive curvature profile. Both use the existing path only.
    oq=data['old_q'];sort=np.argsort(oq[:,3]);center_spline=CubicSpline(oq[sort,3],np.sin(oq[sort,:3]),axis=0)
    ww=[];cc=[];c1=[];c2=[]
    used=set()
    for q in oq:
        nearest=int(np.argmin(abs(old['q'][:,3]-q[3])))
        if abs(old['q'][nearest,3]-q[3])<np.radians(.6):
            if nearest in used:continue
            used.add(nearest);point=old['q'][nearest]
            ww.append(point[3]);cc.append(np.sin(point[:3]));c1.append(np.cos(point[:3])*slope[nearest]);c2.append(center_spline(point[3],2))
        elif abs(q[3])<np.radians(65):
            nearest=int(np.argmin(abs(old['q'][:,3]+q[3])));point=old['q'][nearest]
            ww.append(-point[3]);cc.append(-np.sin(point[:3]));c1.append(np.cos(point[:3])*slope[nearest]);c2.append(-center_spline(point[3],2))
        else:
            ww.append(q[3]);cc.append(np.sin(q[:3]));c1.append(center_spline(q[3],1));c2.append(center_spline(q[3],2))
    ww=np.array(ww);cc=np.array(cc);c1=np.array(c1);c2=np.array(c2);origin=np.argmin(abs(ww));cc[origin]=0.;c1[origin]=slope[0];c2[origin]=0.
    center=PeriodicShepardHermiteField(ww[:,None],cc,c1[:,:,None],c2[:,:,None,None],np.array([.7]),3)
    # Fit the relaxed water profile. Points beyond the acquired scan are
    # explicitly synthetic continuation values of its archived octic model.
    raw=json.loads((ROOT/'global_angular_chart/existing_relaxed_water_reference.json').read_text())
    request=json.loads((ROOT/'one_lam_archive_request.json').read_text());coef=request['electronic_model']['parameters']
    qm=np.radians([r['q_deg'] for r in raw['points']]);e0=raw['points'][0]['energy_hartree'];em=np.array([(r['energy_hartree']-e0)*219474.6313632 for r in raw['points']])
    tail=np.radians(np.arange(100.,181.,10.));tailE=sum(c*tail**(2*i+2) for i,c in enumerate(coef))
    h1=Href[3,3]-Href[3,:3]@np.linalg.solve(Href[:3,:3],Href[:3,3])
    anchor=PeriodicVectorField(np.array([[2]]),np.array([[.5*h1]]),np.ones(1),np.array([1e9]),1,False)
    powers=np.arange(4,19,2)[:,None];basis=PeriodicVectorField(powers,np.zeros((len(powers),1)),np.array([1.5]),np.array([1e9]),1,False)
    qvalue=np.r_[qm,old['q'][:,3],tail];target=np.r_[em,old['energy'],tailE];weights=np.r_[np.ones(len(qm)+5),np.full(len(tail),.005)]
    design=[basis.features(qvalue[:,None])*weights[:,None]];rhs=[(target-anchor.evaluate(qvalue[:,None])[:,0])*weights]
    relaxedH=np.array([a[3,3]-a[3,:3]@np.linalg.solve(a[:3,:3],a[:3,3]) for a in S])
    for order,y,weight in ((1,old['gradient'][:,3],.05),(2,relaxedH,.0025)):
        design.append(basis.features(old['q'][:,3,None],[order])*weight)
        rhs.append((y-anchor.evaluate(old['q'][:,3,None],[order])[:,0])*weight)
    coefficients=np.linalg.lstsq(np.vstack(design),np.concatenate(rhs),rcond=1e-12)[0]
    energy=PeriodicVectorField(np.vstack([[[2]],powers]),np.r_[.5*h1,coefficients][:,None],np.ones(1),np.array([1e9]),1,False)
    # Convert the residual coefficients back from the feature scale.
    converted=np.r_[.5*h1,coefficients/(1.5**powers[:,0])]
    energy=PeriodicVectorField(np.vstack([[[2]],powers]),converted[:,None],np.ones(1),np.array([1e9]),1,False)
    residual_powers=np.array([[6,0,0],[0,6,0],[0,0,6]])
    model=PeriodicValleySurface(Href,3,energy,center,curvature,residual_powers,np.zeros(len(residual_powers)))
    train=source['training'];pairs=[(i,j) for i in range(4) for j in range(i,4)];orders=derivative_orders(4)
    Y=np.array([fit_energy,*fit_gradient.T,*[fit_hessian[:,i,j] for i,j in pairs]])
    A=[];tri=np.tril_indices(6);norm=np.where(tri[0]==tri[1],1.,np.sqrt(2.));ridge=1e-3
    for j,order in enumerate(orders):
        weight=.05**sum(order)
        A.append(np.column_stack([model.gram_features(source['q'][train],order)/norm/.3**4,
            model.residual_features(source['q'][train],order)/.3**6])*weight)
    A=np.vstack(A)
    lipschitz=np.linalg.norm(A,2)**2+ridge
    def positive_fit(b):
        x=np.zeros(A.shape[1]);v=x.copy();acceleration=1.
        for iteration in range(2500):
            z=v-(A.T@(A@v-b)+ridge*v)/lipschitz
            gram=np.zeros((6,6));gram[tri]=z[:len(norm)]/norm;gram[tri[1],tri[0]]=gram[tri]
            e,U=np.linalg.eigh(gram);gram=(U*np.maximum(e,0.))@U.T
            new=np.r_[gram[tri]*norm,np.maximum(z[len(norm):],0.)]
            if np.linalg.norm(new-x)<1e-9*max(1.,np.linalg.norm(x)):x=new;break
            next_acceleration=(1+np.sqrt(1+4*acceleration**2))/2
            v=new+(acceleration-1)/next_acceleration*(new-x);x=new;acceleration=next_acceleration
        gram=np.zeros((6,6));gram[tri]=x[:len(norm)]/norm/.3**4;gram[tri[1],tri[0]]=gram[tri]
        return x,gram,x[len(norm):]/.3**6
    def residual(rates,return_model=False):
        current=PeriodicValleySurface(Href,3,energy,center,curvature,residual_powers,np.zeros(len(residual_powers)),rates)
        b=np.concatenate([(Y[j,train]-current.evaluate(source['q'][train],order))*.05**sum(order) for j,order in enumerate(orders)])
        fitted,gram,c=positive_fit(b)
        if return_model:return PeriodicValleySurface(Href,3,energy,center,curvature,residual_powers,c,rates,gram)
        return np.r_[A@fitted-b,.01*rates]
    optimized=least_squares(residual,np.ones(3),bounds=(np.zeros(3),np.full(3,3.)),max_nfev=100,ftol=1e-8,xtol=1e-8,gtol=1e-7)
    model=residual(optimized.x,True);c=model.residual_coefficients
    path=out/'minimum_measured_valley.json';path.write_text(json.dumps(model.to_dict(),indent=2)+'\n')
    from matrix_dvr.periodic_hermite import periodic_surface_from_dict
    model=periodic_surface_from_dict(json.loads(path.read_text()))
    eye=np.eye(4,dtype=int);H0=np.array([[model.evaluate(np.zeros((1,4)),a+b)[0] for b in eye] for a in eye])
    grid=np.linspace(-np.pi,np.pi,721);profile=energy.evaluate(grid[:,None])[:,0]
    oldH=np.array([[[model.evaluate(q[None],eye[i]+eye[j])[0] for j in range(3)] for i in range(3)] for q in old['q']])
    held=source['validation'];prediction=model.evaluate(source['q']);report=dict(reference_Hessian_error_cm=float(abs(H0-Href).max()),
        old_intrinsic_Hessian_errors_cm=np.max(abs(oldH-K),axis=(1,2)).tolist(),
        old_energy_errors_cm=(model.evaluate(old['q'])-old['energy']).tolist(),
        held_energy_errors_cm=(prediction[held]-fit_energy[held]).tolist(),
        training_energy_RMS_cm=float(np.sqrt(np.mean((prediction[train]-fit_energy[train])**2))),
        full_frozen_field_target_reconstructed=True,
        water_minimum_cm=float(profile.min()),water_minimum_degree=float(np.degrees(grid[np.argmin(profile)])),
        minimum_for_abs_water_above90_cm=float(profile[abs(grid)>=np.pi/2].min()),
        residual_coefficients_cm=c.tolist(),synthetic_continuation_degrees=np.degrees(tail).tolist(),
        softening_rates=model.softening_rates.tolist(),softening_fit_success=bool(optimized.success),
        quartic_relative_prior=ridge,maximum_softening_rate=3.,
        synthetic_points_are_not_electronic_observations=True,new_QM=0,final_DeltaVib_ready=False)
    base.save(out/'measured_valley_audit.json',report);print(json.dumps(report),flush=True)
    if report['reference_Hessian_error_cm']>1e-5:raise ValueError('Valley does not retain the planar reference Hessian')


if __name__=='__main__':main()
