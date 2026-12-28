"""Fit acquired frozen energies directly, with the archived relaxed path.

The same declared bath reconstructs path observations and the final minimum.
The two electronic holdouts do not enter the fit or set its hyperparameters.
"""
from pathlib import Path
import os, sys, json
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT))
import run_normal_parent_active as base
from matrix_dvr.positive_periodic import fit_positive_periodic_surface
from matrix_dvr.periodic_hermite import derivative_orders, PeriodicHermiteSurface
from matrix_dvr.periodic_surface_correction import RelaxedQuadraticBathSurface


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Remote electronic-field interpolation only')
    out=ROOT/'relaxed_response_refinement'
    actual=np.load(ROOT/'global_angular_chart/moving_path_source.npz')
    old=np.load(out/'old_minimum_source.npz')
    bath=base.PeriodicQuadraticBath.from_dict(json.loads((out/'response_measured_mixed_jets.json').read_text()))
    cm=219474.6313632;eye=np.eye(4,dtype=int)
    train=~actual['validation'];fields=bath.evaluate(old['q'],second=True)
    E=(actual['energy_hartree']-actual['energy_hartree'][0])*cm
    G=actual['gradient_hartree'][:,:4]*cm
    H=actual['hessian_hartree'][:,:4,:4]*cm
    minimum_H=np.load(ROOT/'physical_mean_bath/full_minimum_reference_eckart.npz')['reference_H']
    H[0]=minimum_H-fields['energy_lowering_second'][0]
    E[0]=0.;G[0]=0.
    q=np.vstack([actual['q'][train],old['q'][1:]])
    energies=np.r_[E[train],old['energy'][1:]-fields['energy_lowering'][1:]]
    gradients=np.vstack([G[train],old['gradient'][1:]-fields['energy_lowering_first'][1:]])
    hessians=np.concatenate([H[train],old['hessian'][1:]-fields['energy_lowering_second'][1:]])
    pairs=[(i,j) for i in range(4) for j in range(i,4)]
    orders=derivative_orders(4)
    observations=np.array([energies,*gradients.T,*[hessians[:,i,j] for i,j in pairs]])
    frozen,audit=fit_positive_periodic_surface(q,observations,H[0],
        scales=np.maximum(np.max(abs(q),axis=0),.1),orders=orders,
        derivative_weights=[.05**sum(order) for order in orders],
        relative_ridge=1e-6,include_self_octic=True)
    baseline=PeriodicHermiteSurface(minimum_H,4*np.eye(4,dtype=int),np.zeros(4),np.ones(4))
    model=RelaxedQuadraticBathSurface(frozen,bath,baseline)
    path=out/'minimum_frozen_field.json'
    path.write_text(json.dumps(model.to_dict(),indent=2)+'\n')
    from matrix_dvr.periodic_hermite import periodic_surface_from_dict
    model=periodic_surface_from_dict(json.loads(path.read_text()))
    held=actual['validation'];pred=frozen.evaluate(actual['q'],allow_extrapolation=True)
    oldH=np.array([[[model.evaluate(point[None],a+b,allow_extrapolation=True)[0]
        for b in eye] for a in eye] for point in old['q']])
    axes=np.array(np.meshgrid(*([np.radians([-45,-20,0,20,45])]*3+
        [np.linspace(-np.pi,np.pi,73)]),indexing='ij')).reshape(4,-1).T
    values=model.evaluate(axes,allow_extrapolation=True);k=int(np.argmin(values))
    report=dict(held_frozen_energy_errors_cm=(pred[held]-E[held]).tolist(),
        training_frozen_energy_RMS_cm=float(np.sqrt(np.mean((pred[train]-E[train])**2))),
        old_relaxed_energy_errors_cm=(model.evaluate(old['q'],allow_extrapolation=True)-old['energy']).tolist(),
        old_relaxed_Hessian_max_errors_cm=np.max(abs(oldH-old['hessian']),axis=(1,2)).tolist(),
        broad_grid_minimum_cm=float(values[k]),broad_grid_minimum_angles_degrees=np.degrees(axes[k]).tolist(),
        fit_audit=audit,new_QM=0,electronic_holdouts_used_for_training=False,
        frozen_and_relaxed_field_share_one_bath=True,final_DeltaVib_ready=False)
    base.save(out/'frozen_field_scalar_audit.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
