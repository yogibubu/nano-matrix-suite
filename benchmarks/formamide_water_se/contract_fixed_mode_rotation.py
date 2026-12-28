"""Contract saved composite DVR states and the same model's rotation terms."""
import argparse
import json
import os
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','dvr','rotation-reference','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--isotopologue',default='parent')
    a=p.parse_args()
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Verified Mac Studio required')
    from matrix_rovib.lam_rotation import read_lam_rotation_surface,LAMBasis,LAMRotationWorkspace,_lam_contraction_digest
    from matrix_rovib.lam_rotational_observables import lam_rotational_observables
    from matrix_dvr.coordinate_domains import TriangularGaussianDomain,physical_coordinate_momentum_actions
    from matrix_trinity.adiabatic_coriolis import dress_lam_fixed_quadratic_bath_rotation
    a.output.mkdir(parents=True,exist_ok=True)
    s=read_lam_rotation_surface(a.dvr/'surface.npz');z=np.load(a.dvr/'states.npz')
    energies,vectors=z['energies_MHz'],z['vectors'];count=len(energies);MHZ=29979.2458
    basis=LAMBasis(energies,vectors,(),None,'saved_composite_DVR',primitive_size=len(vectors))
    workspace=LAMRotationWorkspace(basis,{},None,_lam_contraction_digest(s),None,count,True,'dvr',None)
    t=np.stack(np.meshgrid(*s.coordinates,indexing='ij'),axis=-1).reshape(-1,3)
    source=a.root/'DVR_three_H/adiabatic_3D'
    original=read_lam_rotation_surface(source/f'isotopes/{a.isotopologue}/Sbig_k4/surface.npz')
    domain=TriangularGaussianDomain.from_dict(original.metadata['domain']);q,J=domain.evaluate(t)
    momenta=physical_coordinate_momentum_actions(s,J.reshape(s.grid_shape+(3,3)),vectors)
    mixed=np.load(a.rotation_reference/f'{a.isotopologue}_rotation.npz')
    cfg=np.load(a.root/'DVR_NH2/chart.npz');ref=cfg['reference_A'];m=mixed['masses_amu']
    x=ref-np.average(ref,axis=0,weights=m)
    inertia=sum(mm*((v@v)*np.eye(3)-np.outer(v,v)) for mm,v in zip(m,x))
    Be=505379.0090099937*np.linalg.inv(inertia)
    _,axes=np.linalg.eigh(Be);axes=axes[:,::-1]
    remainder=mixed['full_VPT2_MHz']-mixed['reduced_VPT2_MHz']
    rows=[]
    for n in sorted(set([min(40,count),count])):
        obs=lam_rotational_observables(s,dict(variables=[],lam_states=n,options=dict(primitive_basis='dvr')),workspace=workspace)
        paired=dress_lam_fixed_quadratic_bath_rotation(energies[:n]/MHZ,vectors[:,:n],momenta[:,:,:n],
            mixed['Ga'],mixed['Gb'],mixed['Hb'],mixed['a'],np.einsum('gs,sbr->gbr',q,mixed['dc']))
        replacement=(paired['paired_tensor_cm']-mixed['harmonic_paired_tensor_cm'])*MHZ
        tensor=np.array(obs['tensor_MHz'])+replacement+axes@np.diag(remainder)@axes.T
        delta=np.linalg.eigvalsh(tensor)[::-1]-np.linalg.eigvalsh(Be)[::-1]
        row=dict(retained_states=n,DeltaVib_MHz=delta.tolist(),full_VPT2_MHz=mixed['full_VPT2_MHz'].tolist(),
            reduced_VPT2_MHz=mixed['reduced_VPT2_MHz'].tolist(),
            correction_tensor_MHz=(tensor-Be).tolist(),equilibrium_tensor_MHz=Be.tolist(),
            paired_replacement_tensor_MHz=replacement.tolist(),
            bare_DVR_tensor_MHz=np.array(obs['tensor_MHz']).tolist())
        rows.append(row)
        (a.output/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(a.isotopologue,json.dumps(row),flush=True)
    np.savez_compressed(a.output/'correction.npz',reference_A=ref,masses_amu=m,
        equilibrium_tensor_MHz=Be,correction_tensor_MHz=tensor-Be,DeltaVib_MHz=delta,
        numerically_qualified=False)


if __name__=='__main__':main()
