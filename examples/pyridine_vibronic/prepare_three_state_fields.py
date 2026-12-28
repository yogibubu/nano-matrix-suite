#!/usr/bin/env python3
"""Assemble the three H20 tuning fields on the unchanged S0 normal basis."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import numpy as np
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data,align_gaussian_vibronic_data
from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign',type=Path)
    parser.add_argument('exports',type=Path)
    args=parser.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Run the numerical assembly on Oracle')
    r=args.campaign;exports=args.exports
    initial=read_gaussian_vibronic_data(exports/'S0_H20.fchk')
    paths={'B1':exports/'npi.fchk','A2':r/'A2_H20_gradient/A2.fchk','B2':exports/'pipi.fchk'}
    with np.load(exports/'pyridine_vertical_fields.npz')as saved:
        basis=saved['S0_normal_basis'];masses=saved['masses_amu']
    mass=np.sqrt(np.repeat(masses,3))
    f=basis.T@(initial['hessian_hartree_per_bohr2']/mass[:,None]/mass[None,:])@basis
    f=.5*(f+f.T)
    np.testing.assert_allclose(f,np.diag(np.diag(f)),atol=1e-12,rtol=0)
    frequencies=np.sqrt(np.diag(f))*HESSIAN_EIGENVALUE_TO_CM
    if len(frequencies)!=27 or min(frequencies)<=0:raise ValueError('The corrected S0 Hessian must be stable')
    qmap=basis/mass[:,None]*(HESSIAN_EIGENVALUE_TO_CM/np.sqrt(CM_PER_HARTREE*frequencies))[None,:]
    np.testing.assert_allclose(qmap.T@initial['hessian_hartree_per_bohr2']@qmap,
        np.diag(frequencies/CM_PER_HARTREE),atol=1e-12,rtol=1e-10)
    g0=basis.T@(initial['gradient_hartree_per_bohr']/mass)
    labels=list(paths);energies=[];gradients=[];dipoles=[];rows={}
    for label,path in paths.items():
        if label=='A2':
            # A Force checkpoint can inherit an obsolete Hessian. Read only
            # its geometry, gradient, energy and transition properties.
            b=_read_fchk_blocks(path)
            scalar=np.array(b['ETran scalars'],int)
            if scalar[0]!=8 or scalar[4]!=2:raise ValueError('Native A2 target is not root 2 of eight states')
            states=np.array(b['ETran state values'])[:128].reshape(8,16)
            state=dict(atomic_numbers=np.array(b['Atomic numbers'],int),masses_amu=initial['masses_amu'],
                coordinates_bohr=np.array(b['Current cartesian coordinates']).reshape(-1,3),
                gradient_hartree_per_bohr=np.array(b['Cartesian Gradient']),
                hessian_hartree_per_bohr2=initial['hessian_hartree_per_bohr2'],
                energy_hartree=float(b['Total Energy']),
                electronic=dict(transition_dipole_au=states[1,1:4],electric_gradient_cartesian=None))
        else:state=read_gaussian_vibronic_data(path)
        state=align_gaussian_vibronic_data(state,initial)
        np.testing.assert_allclose(state['coordinates_bohr'],initial['coordinates_bohr'],atol=1e-7,rtol=0)
        energy=state['energy_hartree']-initial['energy_hartree']
        gradient=basis.T@(state['gradient_hartree_per_bohr']/mass)
        shift=.5*(g0@np.linalg.solve(f,g0)-gradient@np.linalg.solve(f,gradient))
        energies.append(energy);gradients.append(state['gradient_hartree_per_bohr']@qmap)
        dipoles.append(state['electronic']['transition_dipole_au'])
        rows[label]=dict(native_TDA_root={'B1':1,'A2':2,'B2':3}[label],vertical_energy_ev=energy*27.211386245988,
            harmonic_VG_origin_ev=(energy+shift)*27.211386245988,
            vertical_to_origin_shift_ev=shift*27.211386245988,
            gradient_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    dipoles=np.array(dipoles)
    orthogonality=float(abs(dipoles[0]@dipoles[2])/(np.linalg.norm(dipoles[0])*np.linalg.norm(dipoles[2])))
    if orthogonality>1e-6 or np.linalg.norm(dipoles[1])>1e-8:
        raise ValueError('The native C2v FC bright/dark selection rules need inspection')
    output=r/'fields';output.mkdir(exist_ok=True)
    destination=output/'pyridine_three_state_tuning.npz'
    if destination.exists():raise RuntimeError('Preserve the completed field export')
    np.savez_compressed(destination,labels=np.array(labels),frequencies_cm=frequencies,
        electronic_energies_H20_hartree=energies,diagonal_gradients_hartree=np.array(gradients).T,
        initial_gradient_hartree=initial['gradient_hartree_per_bohr']@qmap,
        FC_transition_dipoles_H20_au=dipoles,dimensionless_coordinate_map_bohr=qmap,
        S0_mass_weighted_basis=basis,masses_amu=masses,coordinates_bohr=initial['coordinates_bohr'])
    report=dict(status='THREE_STATE_H20_TUNING_FIELDS_VERIFIED',states=rows,
        S0_hessian_sha256=initial['sha256'],mode_count=27,temperature_K=300,
        bright_dipole_relative_dot_product=orthogonality,A2_FC_dipole_norm_au=float(np.linalg.norm(dipoles[1])),
        field_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),MC_energies_inserted=False,
        nonadiabatic_couplings_inserted=False,spectrum_ready=False,
        curvature='One unchanged corrected H20 S0 Hessian for every diagonal VG surface',
        A2_checkpoint_hessian_used=False,initial_residual_force_retained=True)
    (output/'tuning_qualification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
