"""Fit a common minimum surface to existing frozen and relaxed E/G/H jets."""
from pathlib import Path
import os,sys,json,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT))
import run_normal_parent_active as base
from matrix_dvr.positive_periodic import fit_positive_periodic_surface
from matrix_dvr.periodic_hermite import derivative_orders


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote analytic fit only')
    out=ROOT/'relaxed_response_refinement';old=np.load(os.environ['IA_ONE_LAM_ARCHIVE']);metadata=json.loads((ROOT/'relaxed_hessian_source_metadata.json').read_text())
    chart=base.RetainedBathInternalTreeChart.from_dict(json.loads((ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()));path=chart.path
    order=np.array(json.loads((ROOT/'eckart_physical_mean_bath/coordinates.json').read_text())['bath_order']);ids=np.r_[path.active_indices,order]
    source=np.load(ROOT/'physical_mean_bath/final_source_minimum_eckart/source_minimum.npz')
    q=[];E=[];G=[];S=[];oldgb=[];cm=219474.6313632;bohr=.529177210903
    for k in range(5):
        x=old[f'xyz_{k}_bohr']*bohr;natural=path.tree.values(x);tree_x=path.tree.geometry(natural)
        u,_,vt=np.linalg.svd((x-x.mean(0)).T@(tree_x-tree_x.mean(0)));R=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt;T=np.kron(np.eye(9),R.T)
        D=path.tree.cartesian_jet(tree_x)['tangent'][:,ids]
        H=D.T@(T@old[f'lagrangian_hessian_{k}']@T.T)@D/bohr**2*cm
        g=D.T@T@np.array(metadata[k]['gradient_hartree_per_bohr'])/bohr*cm
        b=-np.linalg.solve(H[4:,4:],g[4:]);schur=H[:4,:4]-H[:4,4:]@np.linalg.solve(H[4:,4:],H[4:,:4])
        theta=natural[path.active_indices]-path.reference_values[path.active_indices];theta=np.arctan2(np.sin(theta),np.cos(theta))
        q.append(theta);E.append((metadata[k]['energy_hartree']-metadata[0]['energy_hartree'])*cm+.5*g[4:]@b)
        G.append(g[:4]+H[:4,4:]@b);S.append(schur);oldgb.append(float(abs(g[4:]).max()))
    q=np.array(q);E=np.array(E);G=np.array(G);S=np.array(S);train=source['training']
    x=np.vstack([source['q'][train],q[1:]]);energies=np.r_[source['energy'][train],E[1:]]
    gradients=np.vstack([source['gradient'][train],G[1:]]);hessians=np.concatenate([source['hessian'][train],S[1:]])
    pairs=[(i,j) for i in range(4) for j in range(i,4)];y=np.array([energies,*gradients.T,*[hessians[:,i,j] for i,j in pairs]])
    scale=np.max(abs(x),axis=0);orders=derivative_orders(4);rows=[]
    for weight in (.02,.05):
        model,audit=fit_positive_periodic_surface(x,y,source['hessian'][0],scales=scale,orders=orders,
            derivative_weights=[weight**sum(o) for o in orders],relative_ridge=1e-6,
            include_self_sextic=True,include_self_octic=True,positive_softening_rates=[1.,1.,1.,0.],max_iterations=5000)
        label=f'minimum_relaxed_octic_w{weight}';(out/f'{label}.json').write_text(json.dumps(model.to_dict(),indent=2)+'\n')
        oldH=np.array([[[model.evaluate(theta[None],np.eye(4,dtype=int)[i]+np.eye(4,dtype=int)[j],allow_extrapolation=True)[0] for j in range(4)] for i in range(4)] for theta in q])
        row=dict(label=label,fit=audit,old_energy_errors_cm=(model.evaluate(q,allow_extrapolation=True)-E).tolist(),
            old_intrinsic_H_error_cm=np.max(abs(oldH[:,:3,:3]-S[:,:3,:3]),axis=(1,2)).tolist(),
            held_energy_errors_cm=(model.evaluate(source['q'][source['validation']],allow_extrapolation=True)-source['energy'][source['validation']]).tolist(),
            old_maximum_residual_bath_gradient_cm=oldgb,new_QM=0,final_DeltaVib_ready=False)
        rows.append(row);base.save(out/'minimum_surface_octic_comparison.json',rows);print(json.dumps(row),flush=True)
    np.savez_compressed(out/'old_minimum_source.npz',q=q,energy=E,gradient=G,hessian=S)


if __name__=='__main__':main()
