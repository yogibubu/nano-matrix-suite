#!/usr/bin/env python3
"""Extract a local signed La/Lb energy-and-dipole jet from completed GDV data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import socket

import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('exports',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--owner-overlay',type=Path,required=True)
    args=p.parse_args()
    assert socket.getfqdn()=='oracle.sns.it'
    import matrix_trinity
    matrix_trinity.__path__.insert(0,str(args.owner_overlay/'matrix_trinity'))
    from matrix_trinity.dipole_diabatization import dipole_quasidiabatic_pair
    from matrix_trinity.dipole_diabatization_jets import dipole_quasidiabatic_first_jet
    from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data,align_gaussian_vibronic_data
    from matrix_qm import cartesian_normal_modes_from_hessian
    from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
    args.output.mkdir(exist_ok=True,parents=True)
    raw={s:read_gaussian_vibronic_data(args.exports/f'{s}.fchk')for s in ['S0','Lb','La']}
    fields={s:align_gaussian_vibronic_data(d,raw['S0'])for s,d in raw.items()}
    reference=fields['S0'];masses=reference['masses_amu'];xyz=reference['coordinates_bohr']
    for value in fields.values():
        np.testing.assert_allclose(value['coordinates_bohr'],xyz,atol=1e-7,rtol=0)
    modes=cartesian_normal_modes_from_hessian(reference['hessian_hartree_per_bohr2'],masses,xyz)
    assert len(modes.frequencies_cm)==42 and min(modes.frequencies_cm)>0
    w=modes.mass_weighted_modes.reshape(42,-1).T
    np.testing.assert_allclose(w.T@w,np.eye(42),atol=1e-10)
    # Native Wilson-GF conversion to dimensionless S0 oscillator coordinates.
    lengths=HESSIAN_EIGENVALUE_TO_CM/np.sqrt(CM_PER_HARTREE*modes.frequencies_cm)
    transform=w/np.sqrt(np.repeat(masses,3))[:,None]*lengths[None,:]
    identity=hashlib.sha256(transform.astype('<f8').tobytes()).hexdigest()
    anchor=raw['La']['electronic']['states'][[2,0],1:4]@fields['La']['alignment']['rotation']
    energies=[];dipoles=[];de=[];dm=[];phase=[]
    for i,state in enumerate(['Lb','La']):
        d=fields[state];opt=d['electronic'];assert opt['electric_gradient_cartesian']is not None
        assert opt['target_state']=={'Lb':3,'La':1}[state]
        mu=opt['transition_dipole_au'];sign=1. if mu@anchor[i]>=0 else -1.
        np.testing.assert_allclose(sign*mu,anchor[i],atol=1e-8,rtol=1e-7)
        energies.append(d['energy_hartree']-reference['energy_hartree'])
        dipoles.append(sign*mu)
        de.append((d['gradient_hartree_per_bohr']-reference['gradient_hartree_per_bohr'])@transform)
        dm.append(sign*opt['electric_gradient_cartesian']@transform)
        phase.append(sign)
    energies=np.array(energies);dipoles=np.array(dipoles);de=np.array(de).T;dm=np.transpose(np.array(dm),(2,0,1))
    a=dipole_quasidiabatic_first_jet(energies,dipoles,de,dm,anchor_dipoles=anchor,
        coordinate_basis_id=identity,coordinate_units=['dimensionless S0 normal q']*42)
    # Independent eigendecomposition replay of the FIRST JET, not new QM data.
    checks=[]
    for step in [1e-4,5e-5]:
        errors=[];muerrors=[]
        for k in range(42):
            plus=dipole_quasidiabatic_pair(energies+step*de[k],dipoles+step*dm[k],anchor_dipoles=anchor)
            minus=dipole_quasidiabatic_pair(energies-step*de[k],dipoles-step*dm[k],anchor_dipoles=anchor)
            errors.append(np.max(abs((plus['hamiltonian']-minus['hamiltonian'])/(2*step)-a['hamiltonian_gradients'][k])))
            muerrors.append(np.max(abs((plus['transition_dipoles']-minus['transition_dipoles'])/(2*step)-a['transition_dipole_gradients'][k])))
        checks.append(dict(step_dimensionless=step,max_hamiltonian_derivative_error_cm=float(max(errors)*CM_PER_HARTREE),max_dipole_derivative_error_au=float(max(muerrors))))
    assert checks[-1]['max_hamiltonian_derivative_error_cm']<1e-3
    assert checks[-1]['max_dipole_derivative_error_au']<1e-6
    _,_,vt=np.linalg.svd(xyz-np.average(xyz,axis=0,weights=masses));normal=vt[-1]
    oop=np.sum((w.T.reshape(42,-1,3)@normal)**2,axis=1)
    coupling=a['hamiltonian_gradients'][:,0,1]*CM_PER_HARTREE
    rows=[dict(mode_index_one_based=k+1,frequency_cm=float(modes.frequencies_cm[k]),
        out_of_plane_mass_weighted_fraction=float(oop[k]),
        lambda_cm_per_dimensionless_q=float(coupling[k]),
        lambda_ev_per_dimensionless_q=float(coupling[k]/CM_PER_HARTREE*27.211386245988),
        diagonal_tuning_Lb_cm=float(a['hamiltonian_gradients'][k,0,0]*CM_PER_HARTREE),
        diagonal_tuning_La_cm=float(a['hamiltonian_gradients'][k,1,1]*CM_PER_HARTREE))for k in range(42)]
    with (args.output/'indole_H20_linear_couplings.csv').open('w',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    np.savez_compressed(args.output/'indole_H20_local_jet.npz',
        electronic_origin_hartree=a['hamiltonian'],electronic_gradients_hartree=a['hamiltonian_gradients'],
        transition_dipoles_au=a['transition_dipoles'],transition_dipole_gradients_au=a['transition_dipole_gradients'],
        adiabatic_to_diabatic=a['adiabatic_to_diabatic'],gram_frame_connection=a['gram_frame_connection'],
        dimensionless_coordinate_map_bohr=transform,frequencies_cm=modes.frequencies_cm,
        original_energies_hartree=energies,original_dipoles_au=dipoles,
        original_energy_gradients_hartree=de,original_dipole_gradients_au=dm)
    report=dict(status='LOCAL_FIRST_JET_VERIFIED',host=socket.getfqdn(),method='GDV TDA-H20/jun-cc-pVTZ',
        states=['Lb root 3','La root 1'],sources={s:d['sha256']for s,d in raw.items()},
        electronic_phase_factors=phase,coordinate_basis_id=identity,
        coordinate_definition='Cartesian displacement = dimensionless_coordinate_map_bohr @ q',
        electronic_origin_ev=(a['hamiltonian']*27.211386245988).tolist(),
        signed_reference_coupling_cm=float(a['hamiltonian'][0,1]*CM_PER_HARTREE),
        largest_linear_couplings=sorted(rows,key=lambda x:abs(x['lambda_cm_per_dimensionless_q']),reverse=True)[:10],
        max_linear_out_of_plane_coupling_cm=float(max(abs(coupling[oop>.99]))),
        origin_energy_reconstruction_error_hartree=float(a['reconstruction_error']),
        origin_dipole_reconstruction_error_au=float(a['dipole_reconstruction_error']),
        independent_jet_replay=checks,new_electronic_points=0,
        qualification_scope='Local analytic dipole-quasidiabatic first derivatives; replay checks the algebra using analytic input jets, not the finite-geometry molecular PES',
        finite_geometry_validation_completed=False,quadratic_out_of_plane_couplings_determined=False,
        high_level_electronic_alignment_applied=False)
    (args.output/'indole_H20_coupling_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':
    main()
