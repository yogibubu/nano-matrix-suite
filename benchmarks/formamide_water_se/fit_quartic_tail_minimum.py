"""Source fit with hard full-parent minimum F2/F4 and positive sixth+ residual."""
from pathlib import Path
import os,sys,json,itertools,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from matrix_dvr.positive_periodic import fit_positive_periodic_surface
from matrix_dvr.periodic_hermite import derivative_orders
from scipy.optimize import minimize


def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote scientific fit only')
    root=ROOT/'physical_mean_bath';out=root/'quartic_tail_minimum';out.mkdir(exist_ok=True);src=np.load(root/'source_schur_minimum/source_minimum.npz');anchor=np.load(root/'parent_minimum_quartic.npz')
    q=src['q'];E=src['energy'];G=src['gradient'];H=src['hessian'];train=src['training'];held=src['validation'];scale=np.max(abs(q[train]),axis=0)
    pairs=[(i,j) for i in range(4) for j in range(i,4)];orders=derivative_orders(4);Y=np.array([E,*G.T,*[H[:,i,j] for i,j in pairs]]);eye=np.eye(4,dtype=int)
    grid=np.load(root/'parent/P4_q11_k3_w33_M80/fields.npz')['q'];wide=np.load(ROOT/'cartesian_normal_bath/parent_anchor.npz')['wide_q'];grid=np.vstack([grid,wide]);rows=[]
    for weight,water in itertools.product((0.,.005),(.35,.5,.7)):
        ell=.4
        selected_orders=[orders[0]] if weight==0 else orders;observations=Y[:1] if weight==0 else Y
        model,audit=fit_positive_periodic_surface(q[train],observations[:,train],anchor['reference_H'],scales=scale,orders=selected_orders,derivative_weights=[weight**sum(o) for o in selected_orders],relative_ridge=1e-6,include_self_octic=True,reference_fourth=anchor['minimum_fourth_cm'],anchor_tail_lengths=[ell]*3+[water])
        label=f'quartic_w{weight}_l{ell}_water{water}';(out/f'{label}.json').write_text(json.dumps(model.to_dict(),indent=2)+'\n');v=model.evaluate(grid,allow_extrapolation=True);minima=[]
        for i in np.argsort(v)[:8]:
            fit=minimize(lambda p:model.evaluate(p[None],allow_extrapolation=True)[0],grid[i],jac=lambda p:np.array([model.evaluate(p[None],e,allow_extrapolation=True)[0] for e in eye]),bounds=[(-np.pi/2,np.pi/2)]*3+[(-np.pi,np.pi)],method='L-BFGS-B');minima.append((float(fit.fun),fit.x.tolist()))
        predicted=model.evaluate(q,allow_extrapolation=True);row=dict(label=label,training_energy_RMS_cm=float(np.sqrt(np.mean((predicted[train]-E[train])**2))),held_energy_errors_cm=(predicted[held]-E[held]).tolist(),global_search_minimum=min(minima),fit_audit=audit,new_QM=0,final_DeltaVib_ready=False)
        rows.append(row);base.save(out/'comparison.json',rows);print(json.dumps(row),flush=True)


if __name__=='__main__':main()
