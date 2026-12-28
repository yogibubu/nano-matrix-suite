"""Match a scalar minimum surface to its actual quadratic bath and old jets.

The frozen-source target is E_min=E_source+energy_lowering(model), with both
derivatives taken from the same analytic bath. It is not the minimum of an
independent local Taylor model with different force/Hessian parameters.
"""
from pathlib import Path
import os,sys,json,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT))
import run_normal_parent_active as base
from matrix_dvr.periodic_shepard import PeriodicShepardHermiteField
from matrix_dvr.periodic_surface_correction import HermiteCorrectedPeriodicSurface
from matrix_dvr.periodic_hermite import periodic_surface_from_dict


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote analytic field fit only')
    out=ROOT/'relaxed_response_refinement';actual=np.load(ROOT/'global_angular_chart/moving_path_source.npz');old=np.load(out/'old_minimum_source.npz')
    base_path=ROOT/os.environ.get('IA_MINIMUM_BASE','physical_mean_bath/final_source_minimum_eckart/positive_w0.005_r1e-06_soft1.0.json')
    original=periodic_surface_from_dict(json.loads(base_path.read_text()))
    bath=base.PeriodicQuadraticBath.from_dict(json.loads((out/'response_measured_mixed_jets.json').read_text()))
    fields=bath.evaluate(actual['q'],second=True);cm=219474.6313632;eye=np.eye(4,dtype=int)
    targetE=(actual['energy_hartree']-actual['energy_hartree'][0])*cm+fields['energy_lowering']
    targetG=actual['gradient_hartree'][:,:4]*cm+fields['energy_lowering_first']
    targetH=actual['hessian_hartree'][:,:4,:4]*cm+fields['energy_lowering_second']
    train=~actual['validation'];q=actual['q'][train]
    dE=targetE[train]-original.evaluate(q,allow_extrapolation=True)
    dG=targetG[train]-np.stack([original.evaluate(q,e,allow_extrapolation=True) for e in eye],axis=-1)
    dH=targetH[train]-np.array([[original.evaluate(q,a+b,allow_extrapolation=True) for b in eye] for a in eye]).transpose(2,0,1)
    dE[0]=0.;dG[0]=0.;dH[0]=0.
    nodes=list(q)+list(-q[1:]);values=list(dE)+list(dE[1:]);first=list(dG)+list(-dG[1:]);second=list(dH)+list(dH[1:])
    for k in range(1,len(old['q'])):
        theta=old['q'][k];a=old['energy'][k]-original.evaluate(theta[None],allow_extrapolation=True)[0]
        b=old['gradient'][k]-np.array([original.evaluate(theta[None],e,allow_extrapolation=True)[0] for e in eye])
        c=old['hessian'][k]-np.array([[original.evaluate(theta[None],e+f,allow_extrapolation=True)[0] for f in eye] for e in eye])
        nodes.extend([theta,-theta]);values.extend([a,a]);first.extend([b,-b]);second.extend([c,c])
    length=float(os.environ.get('IA_SCALAR_CORRECTION_LENGTH','.35'))
    field=PeriodicShepardHermiteField(np.array(nodes),np.array(values)[:,None],np.array(first)[:,None,:],np.array(second)[:,None,:,:],np.array([length]*3+[.7]),3)
    label=os.environ.get('IA_MINIMUM_CORRECTION_LABEL','complete_field')
    if any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in label):raise ValueError('Simple correction label required')
    model=HermiteCorrectedPeriodicSurface(original,field);path=out/f'minimum_{label}_l{length}.json';path.write_text(json.dumps(model.to_dict(),indent=2)+'\n')
    model=periodic_surface_from_dict(json.loads(path.read_text()));prediction=model.evaluate(actual['q']);held=actual['validation']
    oldH=np.array([[[model.evaluate(theta[None],a+b,allow_extrapolation=True)[0] for b in eye] for a in eye] for theta in old['q']])
    axes=np.array(np.meshgrid(*([np.radians([-45,-20,0,20,45])]*3+[np.linspace(-np.pi,np.pi,73)]),indexing='ij')).reshape(4,-1).T
    energy=model.evaluate(axes,allow_extrapolation=True);minimum=int(np.argmin(energy));H0=np.array([[model.evaluate(np.zeros((1,4)),a+b)[0] for b in eye] for a in eye])
    report=dict(held_full_source_energy_errors_cm=(prediction[held]-targetE[held]).tolist(),
        training_full_source_energy_max_error_cm=float(abs(prediction[train]-targetE[train]).max()),
        measured_minimum_Hessian_max_errors_cm=np.max(abs(oldH[1:]-old['hessian'][1:]),axis=(1,2)).tolist(),
        reference_Hessian_error_cm=float(abs(H0-original.baseline.reference_hessian).max()),
        broad_grid_minimum_cm=float(energy[minimum]),broad_grid_minimum_angles_degrees=np.degrees(axes[minimum]).tolist(),
        mean_field_and_scalar_target_identical=True,new_QM=0,final_DeltaVib_ready=False)
    base.save(out/f'{label}_correction_l{length}_audit.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
