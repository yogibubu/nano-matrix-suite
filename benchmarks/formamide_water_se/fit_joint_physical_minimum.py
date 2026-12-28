"""Joint centered-bath scalar fit, avoiding cancellation of extrapolated sheets.

The fitted scalar is the bath minimum. Its frozen sheet is reconstructed as
E_frozen=E_min+1/2 b_star.H.b_star. Thus energy, response and curvature define
one complete quadratic scalar. Analytic support jets are predictions of the
existing trained model; electronic holdouts are used for validation only.
"""
from pathlib import Path
import os,sys,itertools,json,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from matrix_dvr.damped_periodic import fit_damped_periodic_surface
from matrix_dvr.periodic_hermite import derivative_orders
from scipy.optimize import minimize


def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote scientific fitting only')
    root=ROOT/'physical_mean_bath';out=root/'joint_minimum';out.mkdir(exist_ok=True)
    model=base.PeriodicQuadraticBath.from_dict(json.loads((root/'d4_l0.4_r1e-06.json').read_text()));surface=base.DampedPeriodicHermiteSurface.from_dict(json.loads((ROOT/'global_angular_chart/damped_periodic_case9.json').read_text()))
    source=np.load(root/'source.npz');q=source['q'];v=model.evaluate(q,second=True);b=v['response'];b1=v['response_first'];b2=v['response_second'];H=v['hessian'];H1=v['hessian_first'];H2=v['hessian_second'];g=v['force']
    lowH=np.einsum('pist,pi->pst',b2,g)-np.einsum('pis,pij,pjt->pst',b1,H,b1)
    mix=np.einsum('pis,pijt,pj->pst',b1,H1,b);lowH-=mix+mix.swapaxes(-1,-2);lowH-=.5*np.einsum('pi,pijst,pj->pst',b,H2,b)
    lowG=v['energy_lowering_first'];eye=np.eye(4,dtype=int);pairs=[(i,j) for i in range(4) for j in range(i,4)];orders=derivative_orders(4)
    E=surface.evaluate(q,allow_extrapolation=True)+v['energy_lowering'];G=np.stack([surface.evaluate(q,e,allow_extrapolation=True) for e in eye],axis=-1)+lowG
    Hess=np.array([[surface.evaluate(q,e+f,allow_extrapolation=True) for f in eye] for e in eye]).transpose(2,0,1)+lowH
    observations=np.array([E,*G.T,*[Hess[:,i,j] for i,j in pairs]])
    actual=np.load(ROOT/'global_angular_chart/moving_path_source.npz');native=np.load(ROOT/'analytic_4D/native_source.npz');bath=np.array(json.loads((root/'coordinates.json').read_text())['bath_order']);oldb=np.array([k for k in range(21) if k not in json.loads((root/'coordinates.json').read_text())['active_indices']]);perm=np.array([np.flatnonzero(oldb==k)[0] for k in bath]);cm=219474.6313632
    ga=actual['gradient_hartree'][:,4+perm]*cm;ga-=ga[0];Ha=actual['hessian_hartree'][:,4+perm[:,None],4+perm[None,:]]*cm;ba=-np.linalg.solve(Ha,ga[...,None])[...,0]
    actualE=(native['energy_hartree']-native['energy_hartree'][0])*cm+.5*np.einsum('pi,pi->p',ga,ba);held=source['validation'];scale=np.max(abs(q),axis=0)
    grid=np.load(root/'parent/P4_q11_k3_w33_M80/fields.npz')['q'];wide=np.load(ROOT/'cartesian_normal_bath/parent_anchor.npz')['wide_q'];grid=np.vstack([grid,wide]);rows=[]
    for degree,ell,ridge in itertools.product((4,6),(.6,.8),(1e-6,)):
        powers=[p for p in itertools.product(range(degree+1),repeat=4) if sum(p)==4 or (degree==6 and sum(p)==6)]
        if degree==4:powers.extend(6*np.eye(4,dtype=int))
        fitted,audit=fit_damped_periodic_surface(q,observations,Hess[0],powers=powers,feature_scales=scale,tail_lengths_radian=[ell]*3+[1.5],orders=orders,derivative_weights=[.15**sum(o) for o in orders],relative_ridge=ridge,envelope_power=4)
        label=f'd{degree}_l{ell}_r{ridge}';(out/f'{label}.json').write_text(json.dumps(fitted.to_dict(),indent=2)+'\n');values=fitted.evaluate(grid,allow_extrapolation=True);order=np.argsort(values)[:12];minima=[]
        for start in grid[order]:
            result=minimize(lambda p:fitted.evaluate(p[None],allow_extrapolation=True)[0],start,jac=lambda p:np.array([fitted.evaluate(p[None],e,allow_extrapolation=True)[0] for e in eye]),bounds=[(-np.pi/2,np.pi/2)]*3+[(-np.pi,np.pi)],method='L-BFGS-B');minima.append((float(result.fun),result.x.tolist()))
        row=dict(label=label,source_energy_max_error_cm=float(abs(fitted.evaluate(q,allow_extrapolation=True)-E).max()),held_actual_energy_errors_cm=(fitted.evaluate(q,allow_extrapolation=True)[held]-actualE[held]).tolist(),global_search_minimum=min(minima),fit_audit=audit,new_QM=0,final_DeltaVib_ready=False)
        rows.append(row);print(json.dumps(row),flush=True)
    base.save(out/'comparison.json',rows);np.savez_compressed(out/'source_minimum.npz',q=q,energy=E,gradient=G,hessian=Hess,actual_energy=actualE,held=held)


if __name__=='__main__':main()
