"""Hermite fit of minimized source quadratic Taylor expansions.

For each acquired E,g,H, eliminate the transverse displacement algebraically:
E_min=E-gb.Hbb^-1.gb/2, G_min=Gq-Hqb.Hbb^-1.gb,
H_min=Hqq-Hqb.Hbb^-1.Hbq. These are exact jets of that local quadratic
Taylor approximation; no derivative of an interpolated Hessian is treated as
an electronic observation. Ten training points and two untouched holdouts.
"""
from pathlib import Path
import os,sys,json,itertools,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from matrix_dvr.positive_periodic import fit_positive_periodic_surface
from matrix_dvr.damped_periodic import fit_damped_periodic_surface
from matrix_dvr.periodic_hermite import derivative_orders
from scipy.optimize import minimize


def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote source fit only')
    root=ROOT/'physical_mean_bath';out=root/'final_source_minimum_eckart';out.mkdir(exist_ok=True)
    actual=np.load(ROOT/'global_angular_chart/moving_path_source.npz');native=np.load(ROOT/'analytic_4D/native_source.npz');metadata=json.loads((root/'coordinates.json').read_text());oldb=np.array([k for k in range(21) if k not in metadata['active_indices']]);permutation=np.array([np.flatnonzero(oldb==k)[0] for k in metadata['bath_order']]);indices=np.r_[np.arange(4),4+permutation];cm=219474.6313632
    q=actual['q'];g=actual['gradient_hartree'][:,indices]*cm;g[:,4:]-=g[0,4:];H=actual['hessian_hartree'][:,indices[:,None],indices[None,:]]*cm
    b=-np.linalg.solve(H[:,4:,4:],g[:,4:,None])[...,0]
    E=(native['energy_hartree']-native['energy_hartree'][0])*cm+.5*np.einsum('pi,pi->p',g[:,4:],b)
    G=g[:,:4]+np.einsum('pij,pj->pi',H[:,:4,4:],b)
    Hbq=np.linalg.solve(H[:,4:,4:],H[:,4:,:4]);S=H[:,:4,:4]-H[:,:4,4:]@Hbq
    held=actual['validation'];train=~held&~actual['reference'];pairs=[(i,j) for i in range(4) for j in range(i,4)];orders=derivative_orders(4);Y=np.array([E,*G.T,*[S[:,i,j] for i,j in pairs]]);scale=np.max(abs(q[train]),axis=0)
    grid=np.load(root/'parent/P4_q11_k3_w33_M80/fields.npz')['q'];wide=np.load(ROOT/'cartesian_normal_bath/parent_anchor.npz')['wide_q'];grid=np.vstack([grid,wide]);eye=np.eye(4,dtype=int);rows=[]
    reference=np.load(root/'full_minimum_reference_eckart.npz');S[0]=reference['reference_H']
    candidates=[('positive',.005,1e-6,1.)]
    for kind,weight,ridge,rate in candidates:
        selected_orders=[orders[0]] if weight==0 else orders;selected_y=Y[:1] if weight==0 else Y
        weights=[weight**sum(o) for o in selected_orders]
        if kind=='positive':model,audit=fit_positive_periodic_surface(q[train],selected_y[:,train],S[0],scales=scale,orders=selected_orders,derivative_weights=weights,relative_ridge=ridge,include_self_sextic=True,positive_softening_rates=[rate]*3+[0.],max_iterations=5000)
        else:
            powers=[p for p in itertools.product(range(5),repeat=4) if sum(p)==4]+[tuple(p) for p in 6*np.eye(4,dtype=int)]
            model,audit=fit_damped_periodic_surface(q[train],Y[:,train],S[0],powers=powers,feature_scales=scale,tail_lengths_radian=[.6]*3+[1.5],orders=orders,derivative_weights=weights,relative_ridge=ridge,envelope_power=4)
        label=f'{kind}_w{weight}_r{ridge}_soft{rate}';(out/f'{label}.json').write_text(json.dumps(model.to_dict(),indent=2)+'\n');v=model.evaluate(grid,allow_extrapolation=True);minima=[]
        for i in np.argsort(v)[:8]:
            fit=minimize(lambda x:model.evaluate(x[None],allow_extrapolation=True)[0],grid[i],jac=lambda x:np.array([model.evaluate(x[None],e,allow_extrapolation=True)[0] for e in eye]),bounds=[(-np.pi/2,np.pi/2)]*3+[(-np.pi,np.pi)],method='L-BFGS-B');minima.append((float(fit.fun),fit.x.tolist()))
        predicted=model.evaluate(q,allow_extrapolation=True);row=dict(label=label,training_energy_RMS_cm=float(np.sqrt(np.mean((predicted[train]-E[train])**2))),held_energy_errors_cm=(predicted[held]-E[held]).tolist(),source_minima_cm=E.tolist(),global_search_minimum=min(minima),fit_audit=audit,new_QM=0,final_DeltaVib_ready=False)
        rows.append(row);base.save(out/'comparison.json',rows);print(json.dumps(row),flush=True)
    np.savez_compressed(out/'source_minimum.npz',q=q,energy=E,gradient=G,hessian=S,validation=held,training=train,reference=actual['reference'],reference_F2_full=H[0])


if __name__=='__main__':main()
