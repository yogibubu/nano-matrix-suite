#!/usr/bin/env python3
"""Prepare pyridine VG fields and diagnose unstable modes using native owners.

No electronic jobs or DVR potential points are generated. Cartesian tensors
are rotated to the common S0 frame; residual ground-state forces are retained.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import socket

import numpy as np
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import cartesian_normal_modes_from_hessian
from matrix_trinity.vibronic_gaussian import (
    read_gaussian_vibronic_data, align_gaussian_vibronic_data,
)
from matrix_trinity.vibronic_harmonic import (
    ESALCHarmonicState, harmonic_vibronic_from_esalc,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('this molecular analysis runs on verified Oracle')
    root = args.directory
    fields = {s: read_gaussian_vibronic_data(root/f'{s}.fchk')
              for s in ['S0_H20', 'npi', 'pipi']}
    initial = fields['S0_H20']
    fields = {s: align_gaussian_vibronic_data(v, initial) for s,v in fields.items()}
    for value in fields.values():
        np.testing.assert_allclose(value['coordinates_bohr'], initial['coordinates_bohr'], atol=1e-7, rtol=0)
        assert value['alignment']['mass_weighted_rmsd_bohr'] < 1e-7
    modes = {s: cartesian_normal_modes_from_hessian(v['hessian_hartree_per_bohr2'],
              v['masses_amu'], v['coordinates_bohr']) for s,v in fields.items()}
    base = modes['S0_H20'].mass_weighted_modes.reshape(27,33).T
    np.testing.assert_allclose(base.T@base, np.eye(27), atol=1e-10)
    masses = np.repeat(initial['masses_amu'],3)
    sqrtm = np.sqrt(masses)
    xyz = initial['coordinates_bohr']
    _,_,right = np.linalg.svd(xyz-np.average(xyz,axis=0,weights=initial['masses_amu']))
    normal = right[-1]
    symbols = ['N' if z == 7 else 'C' if z == 6 else 'H' for z in initial['atomic_numbers']]
    labels = [f'{s}{i+1}' for i,s in enumerate(symbols)]
    ring = [(0,4),(4,2),(2,1),(1,3),(3,5),(5,0)]
    ch = [(2,6),(3,7),(4,8),(5,9),(1,10)]
    saved = dict(coordinates_bohr=xyz,masses_amu=initial['masses_amu'],
                 S0_normal_basis=base,plane_normal=normal)
    report = dict(schema='matrix.pyridine.vertical_fields.v1',
        status='PREPARED',host=socket.getfqdn(),method='TDA-H20/jun-cc-pVTZ',
        sources={s:v['sha256'] for s,v in fields.items()},atom_labels=labels,
        atomic_order='native input/checkpoint order',
        gradients_source='existing analytic excited-state Hessian jobs at the S0 geometry',
        new_electronic_jobs=0,unstable_modes={},VG_models={},promoted_coordinates={})
    promoted = {}
    for state in ['npi','pipi']:
        data = fields[state]
        vecs = modes[state].mass_weighted_modes.reshape(27,33)
        rows = []
        for idx in np.flatnonzero(modes[state].frequencies_cm < 0):
            v = vecs[idx].copy()
            cart = (v/sqrtm).reshape(11,3)
            oop = float(np.sum((v.reshape(11,3)@normal)**2)/np.sum(v*v))
            changes = []
            for i,j in ring+ch:
                delta = xyz[j]-xyz[i]
                derivative = float(delta@(cart[j]-cart[i])/np.linalg.norm(delta))
                changes.append(dict(bond=f'{labels[i]}-{labels[j]}',derivative_per_mass_weighted_Q=derivative))
            scale = max(abs(x['derivative_per_mass_weighted_Q']) for x in changes)
            for x in changes:
                x['relative_bond_change'] = x['derivative_per_mass_weighted_Q']/scale if oop < .99 else None
            # Independently replay the bond derivatives by finite geometry
            # displacements; these evaluations require no electronic jobs.
            step = 1e-4
            for entry,(i,j) in zip(changes,ring+ch):
                plus,minus = xyz+step*cart,xyz-step*cart
                finite = (np.linalg.norm(plus[j]-plus[i])-np.linalg.norm(minus[j]-minus[i]))/(2*step)
                np.testing.assert_allclose(finite,entry['derivative_per_mass_weighted_Q'],atol=1e-9,rtol=1e-7)
            weights = base.T@v
            ranking = sorted(range(27),key=lambda j:abs(weights[j]),reverse=True)[:6]
            row = dict(mode_index_zero_based=int(idx),frequency_cm=float(modes[state].frequencies_cm[idx]),
                out_of_plane_mass_weighted_fraction=oop,
                atomic_mass_weighted_fraction=(np.sum(v.reshape(11,3)**2,axis=1)).tolist(),
                cartesian_mode_direction_per_sqrt_amu=cart.tolist(),
                bond_changes=changes,
                S0_mode_content=[dict(mode_index_zero_based=int(j),frequency_cm=float(modes['S0_H20'].frequencies_cm[j]),squared_overlap=float(weights[j]**2))for j in ranking])
            rows.append(row)
            saved[f'{state}_unstable_mode_{idx}_mass_weighted'] = v
            if oop > .99:
                if state in promoted:
                    raise ValueError('more than one out-of-plane unstable direction; review the explicit DVR space')
                projected = base@(base.T@v)
                report['promoted_coordinates'][state] = dict(source_mode_index_zero_based=int(idx),
                    source_frequency_cm=row['frequency_cm'],vibrational_projection_norm=float(np.linalg.norm(projected)))
                promoted[state] = projected/np.linalg.norm(projected)
        report['unstable_modes'][state] = rows
        for key in ['gradient_hartree_per_bohr','hessian_hartree_per_bohr2']:
            saved[f'{state}_{key}'] = data[key]
        saved[f'{state}_gradient_in_S0_mass_weighted_normal_coordinates'] = base.T@(data['gradient_hartree_per_bohr']/sqrtm)
        # Independent rotation-invariant norm check on every extracted gradient.
        original = read_gaussian_vibronic_data(root/f'{state}.fchk')
        np.testing.assert_allclose(np.linalg.norm(data['gradient_hartree_per_bohr']),
            np.linalg.norm(original['gradient_hartree_per_bohr']),rtol=1e-12)
    saved['S0_gradient_hartree_per_bohr'] = initial['gradient_hartree_per_bohr']
    saved['S0_hessian_hartree_per_bohr2'] = initial['hessian_hartree_per_bohr2']
    report['out_of_plane_direction_overlap'] = float(abs(promoted['npi']@promoted['pipi']))
    for target in ['npi','pipi']:
        direction = promoted[target]
        coefficient = base.T@direction
        _,_,right = np.linalg.svd(coefficient[None,:],full_matrices=True)
        spectators = base@right[1:].T
        combined = np.column_stack((direction,spectators))
        np.testing.assert_allclose(combined.T@combined,np.eye(27),atol=1e-10)
        saved[f'{target}_DVR_direction_mass_weighted'] = direction
        saved[f'{target}_spectator_basis'] = spectators
        # Retain ALL mixed force terms for subsequent DVR/spectator assembly.
        for name,value in fields.items():
            k = value['hessian_hartree_per_bohr2']/sqrtm[:,None]/sqrtm[None,:]
            saved[f'{target}_split_{name}_F'] = combined.T@k@combined
            saved[f'{target}_split_{name}_g'] = combined.T@(value['gradient_hartree_per_bohr']/sqrtm)
        for frame,basis in [('full27',base),('spectators26',spectators)]:
            ident = hashlib.sha256(basis.astype('<f8').tobytes()).hexdigest()
            f0 = basis.T@(initial['hessian_hartree_per_bohr2']/sqrtm[:,None]/sqrtm[None,:])@basis
            f0 = .5*(f0+f0.T)
            def make_state(name):
                gradient = basis.T@(fields[name]['gradient_hartree_per_bohr']/sqrtm)
                return ESALCHarmonicState(f0,np.eye(basis.shape[1]),np.zeros(basis.shape[1]),ident,gradient,name)
            ground,final = make_state('S0_H20'),make_state(target)
            # Native gVH with copied S0 curvature is VG retaining the small
            # residual S0 force rather than silently forcing it to zero.
            model = harmonic_vibronic_from_esalc(ground,final,
                electronic_gap_cm=(fields[target]['energy_hartree']-initial['energy_hartree'])*CM_PER_HARTREE,
                transition_dipole_au=fields[target]['electronic']['transition_dipole_au'],pes_model='gVH')
            shift = np.linalg.solve(f0,final.gradient_hartree)-np.linalg.solve(f0,ground.gradient_hartree)
            expected = np.sqrt(model.final_frequencies_cm)*np.linalg.solve(
                ground.modes()[1],shift)
            np.testing.assert_allclose(model.final_shift_dimensionless,expected,atol=1e-9,rtol=1e-9)
            report['VG_models'][f'{target}_{frame}'] = dict(origin_cm=model.origin_cm,
                initial_frequencies_cm=model.initial_frequencies_cm.tolist(),
                final_shift_dimensionless=model.final_shift_dimensionless.tolist(),
                electronic_gap_ev=(fields[target]['energy_hartree']-initial['energy_hartree'])*27.211386245988,
                ground_gradient_norm=float(np.linalg.norm(ground.gradient_hartree)),
                excited_gradient_norm=float(np.linalg.norm(final.gradient_hartree)),
                transition_dipole_au=model.transition_dipole_au.real.tolist(),
                approximation='VG: S0 curvature plus analytic excited-state gradient',
                ground_residual_gradient_retained=True,
                independent_displacement_check=True,provenance=model.provenance)
    np.savez_compressed(root/'pyridine_vertical_fields.npz',**saved)
    with (root/'pyridine_vertical_gradients.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['atom','coordinate','position_bohr','S0_gradient_Eh_per_bohr',
                         'npi_gradient_Eh_per_bohr','pipi_gradient_Eh_per_bohr'])
        for i,label in enumerate(labels):
            for j,axis in enumerate('xyz'):
                writer.writerow([label,axis,xyz[i,j],*[fields[s]['gradient_hartree_per_bohr'][3*i+j]
                    for s in ['S0_H20','npi','pipi']]])
    (root/'pyridine_vertical_analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items()if k not in ['VG_models','unstable_modes']}))
    for state,rows in report['unstable_modes'].items():
        for row in rows:
            print(state,json.dumps(row))


if __name__ == '__main__':
    main()
