"""Assemble a diagnostic parent hybrid from the matched normal-bundle model."""
from pathlib import Path
import json,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT))
import run_normal_parent_active as base
from run_mean_adiabatic_parent import polynomial_grid_gradient
from matrix_trinity.adiabatic_coriolis import dress_lam_fixed_quadratic_bath_rotation


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote nuclear work only')
    nq=int(os.environ.get('IA_NORMAL_QUADRATURE','9'));nw=int(os.environ.get('IA_NORMAL_PERIODIC_QUADRATURE','17'))
    degree=int(os.environ.get('IA_NORMAL_DEGREE','4'));kw=int(os.environ.get('IA_NORMAL_FOURIER','3'))
    folder=ROOT/f'cartesian_normal_bath/parent_active/P{degree}_q{nq}_k{kw}_w{nw}_sigma0.3';f=np.load(folder/'fields.npz');states=np.load(folder/'states.npz')
    partition=np.load(ROOT/'cartesian_normal_bath/predictive_hermite/partition.npz')
    basis=base.pruned_gaussian_fourier_quadrature([np.pi/2]*3,[.3]*3,degree,[nq]*3,kw,nw)
    q=basis['points'];center=int(np.argmin(np.linalg.norm(q,axis=1)));root=np.exp(.5*(f['log_volume']-f['log_volume'][center]))
    R=states['physical_basis_transform'];u=(root[:,None]*basis['values'])@R
    p=(root[:,None,None]*basis['momenta'])@R
    axes=[a['points'] for a in basis['axes']]+[np.unique(q[:,3])];gradient=polynomial_grid_gradient(f['log_volume'],axes)
    p-=.5j*gradient[:,:,None]*u[:,None,:]
    e=states['energies_cm'];C=states['vectors'];result=json.loads((folder/'result.json').read_text());rows=[]
    intrinsic=np.asarray(result['active_rotational_tensor_MHz'])
    for n in sorted(set((80,120,180,len(e)))):
        n=min(n,len(e));pair=dress_lam_fixed_quadratic_bath_rotation(e[:n],u@C[:,:n],p@C[:,:n],
            partition['active_kinetic'],partition['bath_kinetic'],partition['bath_force'],partition['coupling_a'],
            np.einsum('gs,sbr->gbr',np.sin(q),partition['coupling_c_derivative']))
        correction=pair['paired_tensor_cm']*29979.2458
        total=intrinsic+correction+partition['remainder_tensor_MHz'];ABC=np.linalg.eigvalsh(total)[::-1]
        row=dict(retained_active_states=n,paired_tensor_MHz=correction,hybrid_ABC_MHz=ABC,
            hybrid_DeltaVib_MHz=ABC-np.linalg.eigvalsh(partition['equilibrium_tensor_MHz'])[::-1])
        rows.append(row);print(json.dumps(row,default=lambda a:a.tolist()),flush=True)
    report=dict(schema='matrix.benchmark.normal_parent_hybrid_pilot.v1',new_QM=0,cases=rows,
        full_field_modes=21,full_field_modes_removed=False,final_DeltaVib_ready=False,
        quadrature_basis_and_continuation_convergence_still_required=True,
        fixed_origin_paired_approximation=True)
    base.save(folder/'hybrid_pilot.json',report)
    base.save(folder.parent/'status.json',dict(stage='normal_parent_hybrid_pilot_complete',result=str(folder/'hybrid_pilot.json'),new_QM=0,final_DeltaVib_ready=False))


if __name__=='__main__':main()
