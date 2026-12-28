"""Training-only regularized direct periodic E/G selection from finite saved data."""
import argparse,json,hashlib,socket
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from matrix_architect.fourier_force_fit import fit_regularized_fourier_energy_gradient


def energies(surface,q):
    phase=np.asarray(q)@np.asarray(surface.wavevectors).T
    return surface.constant_hartree+np.cos(phase)@surface.cosine_coefficients_hartree+np.sin(phase)@surface.sine_coefficients_hartree


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('specification',type=Path);p.add_argument('delta_result',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--reference-deg',nargs=2,type=float,required=True);p.add_argument('--expected-host',required=True)
    a=p.parse_args()
    if socket.getfqdn()!=a.expected_host:raise RuntimeError('Compute host identity mismatch')
    a.output.mkdir(parents=True,exist_ok=True);spec=json.loads(a.specification.read_text());delta=json.loads(a.delta_result.read_text())
    report=dict(host=socket.getfqdn(),new_electronic_jobs=0,selection='Grouped leave-one-training-geometry-out E/G; exact reference retained; controls not used for selection',control_scope='Previously examined controls, not fresh blind validation',cases={})
    for name,case in spec['cases'].items():
        old=json.loads(Path(case['baseline_observations_file']).read_text())
        for k in case['baseline_observations_keys']:old=old[k]
        ds=delta['cases'][name];observations=[]
        for point in case['points']:
            b=next(v for v in old if Path(v['path']).stem==point['baseline_stem'])
            h=hashlib.sha256(Path(point['fchk']).read_bytes()).hexdigest()
            d=next(v for v in ds['frozen']['fit_observations']+ds['controls'] if v['target_sha256']==h)
            observations.append(dict(phases=b['phases'],energy=b['energy']+d['energy'],gradient=(np.asarray(b['gradient'])+d['gradient']).tolist(),role=point['role']))
        train=[v for v in observations if v['role']=='fit'];anchor=next(i for i,v in enumerate(train) if all(x==0 for x in v['phases']))
        q=np.array([v['phases'] for v in train]);e=(np.array([v['energy'] for v in train])-train[anchor]['energy'])*219474.6313705;g=np.array([v['gradient'] for v in train])*219474.6313705
        phase=np.deg2rad(a.reference_deg) if name=='S1' else np.deg2rad([37.07872,-37.07931])
        axis=np.linspace(-np.pi/2,np.pi/2,41,endpoint=False);grid=np.array([(x,y) for x in axis for y in axis])-phase
        candidates=[];best=None
        for order in (1,2,3,4):
            waves=[(2*i,2*j) for i in range(order+1) for j in range(-order,order+1) if (i>0 or j>0) and abs(i)+abs(j)<=order]
            for even in (False,True):
                for lam in (1e-8,1e-6,1e-4,.01,.1,1.):
                    kwargs=dict(wavevectors=waves,regularization=lam,derivative_weight_radian=.15,even_origin_radian=-phase if even else None)
                    try:
                        surface,audit=fit_regularized_fourier_energy_gradient(q,e,g,anchor_index=anchor,**kwargs)
                        cv=[]
                        for omit in range(len(q)):
                            if omit==anchor:continue
                            keep=[i for i in range(len(q)) if i!=omit]
                            f,_=fit_regularized_fourier_energy_gradient(q[keep],e[keep],g[keep],anchor_index=keep.index(anchor),**kwargs)
                            energy,gradient,_=f.derivatives(q[omit]);cv.append([energy-e[omit],*(gradient-g[omit])])
                        cv=np.array(cv);score=float(max(np.sqrt(np.mean(cv[:,0]**2))/50,np.sqrt(np.mean(cv[:,1:]**2))/250))
                        gv=energies(surface,grid);minimum=float(gv.min());eligible=minimum>=-50
                        c=dict(order=order,even=even,regularization=lam,cv_score=score,cv_errors=cv.tolist(),grid_minimum_cm=minimum,grid_maximum_cm=float(gv.max()),eligible=eligible)
                        candidates.append(c)
                        if eligible and (best is None or (score,order)<best[0]):best=((score,order),surface,audit,c)
                    except (ValueError,np.linalg.LinAlgError) as error:candidates.append(dict(order=order,even=even,regularization=lam,error=str(error)))
        if best is None:
            report['cases'][name]=dict(candidates=candidates,status='No shape-eligible training-selected model');continue
        _,surface,audit,selected=best
        values=energies(surface,grid).reshape(len(axis),len(axis))
        mask=np.ones(values.shape,bool)
        for j in range(2):
            for step in (-1,1):mask &= values<=np.roll(values,step,j)
        starts=grid[mask.ravel()]
        minima=[]
        for start in starts:
            opt=minimize(lambda x:surface.derivatives(x)[0],start,jac=lambda x:surface.derivatives(x)[1],method='BFGS',tol=1e-8)
            x=(opt.x+phase+np.pi/2)%np.pi-np.pi/2-phase
            if all(np.linalg.norm((x-np.array(v['phases'])+np.pi/2)%np.pi-np.pi/2)>1e-4 for v in minima):
                val,_,H=surface.derivatives(x);minima.append(dict(phases=x.tolist(),energy_cm=float(val),hessian_eigenvalues_cm=np.linalg.eigvalsh(H).tolist()))
        training_errors=[]
        for point,energy,gradient in zip(q,e,g):
            pe,pg,_=surface.derivatives(point)
            training_errors.append(dict(energy_error_cm=float(pe-energy),gradient_errors_cm_per_rad=(pg-gradient).tolist()))
        frozen=dict(surface_cm=surface.to_dict(),selected=selected,fit_audit=audit,training_errors=training_errors,landscape_grid_count_per_coordinate=len(axis),landscape_local_grid_seeds=len(starts),reference_absolute_energy_hartree=train[anchor]['energy'],minima=minima)
        (a.output/(name+'-frozen.json')).write_text(json.dumps(frozen,indent=2)+'\n')
        controls=[]
        for v in observations:
            if v['role']!='validation':continue
            energy,gradient,_=surface.derivatives(v['phases']);controls.append(dict(phases=v['phases'],energy_error_cm=float(energy-(v['energy']-train[anchor]['energy'])*219474.6313705),gradient_errors_cm_per_rad=(gradient-np.array(v['gradient'])*219474.6313705).tolist()))
        report['cases'][name]=dict(frozen=frozen,candidates=candidates,controls=controls,qualified_controls=all(abs(c['energy_error_cm'])<=50 and max(abs(np.array(c['gradient_errors_cm_per_rad'])))<=250 for c in controls))
        print(name,selected,controls,minima,flush=True)
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
