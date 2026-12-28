#!/usr/bin/env python3
"""Converge the approved 300-K pyridine A2 LVC comparison on Oracle."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import time
import numpy as np
from matrix_trinity.thermofield_lvc import (thermofield_parameters,
    weighted_thermofield_hamiltonian,gaussian_lanczos_profile,analytic_harmonic_fc_profile)
from numba import set_num_threads

EV_CM=8065.543937349211


def write(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')


def symmetry_restore(data,nuclear):
    """Restore known C2v selection rules; quantify all removed roundoff."""
    xyz=nuclear['coordinates_bohr'];masses=nuclear['masses_amu'];q=nuclear['dimensionless_coordinate_map_bohr'].reshape(len(xyz),3,-1)
    xyz=xyz-np.average(xyz,axis=0,weights=masses)
    normal=np.linalg.svd(xyz,full_matrices=False)[2][-1]
    axis=xyz[0]/np.linalg.norm(xyz[0])
    reflect_plane=np.eye(3)-2*np.outer(normal,normal)
    reflect_vertical=2*np.outer(axis,axis)+2*np.outer(normal,normal)-np.eye(3)
    characters=[];errors=[]
    for reflection in (reflect_plane,reflect_vertical):
        moved=xyz@reflection.T
        permutation=np.argmin(np.linalg.norm(moved[:,None]-xyz[None],axis=2),axis=1)
        if len(set(permutation))!=len(xyz) or np.max(abs(masses-masses[permutation]))>1e-8:
            raise ValueError('molecular symmetry must permute equal nuclei')
        if np.max(np.linalg.norm(moved-xyz[permutation],axis=1))>1e-6:
            raise ValueError('geometry is not the common C2v reference')
        transformed=np.einsum('ij,ajk->aik',reflection,q)[permutation]
        overlap=np.einsum('aik,aik->k',q,transformed)/np.einsum('aik,aik->k',q,q)
        if np.max(abs(abs(overlap)-1))>1e-7:raise ValueError('normal-mode symmetry not resolved')
        characters.append(np.where(overlap>0,1,-1));errors.append(float(np.max(abs(abs(overlap)-1))))
    labels=[{(1,1):'A1',(-1,-1):'A2',(-1,1):'B1',(1,-1):'B2'}[tuple(x)] for x in zip(*characters)]
    electronic=[(-1,1),(-1,-1),(1,-1)] # B1, A2, B2 in the molecular frame.
    raw=data['linear_couplings_cm'];g=raw.copy();g0=data['initial_gradient_cm'].copy()
    for k in range(len(labels)):
        if labels[k]!='A1':g0[k]=0.
        for a in range(3):
            for b in range(3):
                product=tuple(electronic[a][j]*electronic[b][j] for j in range(2))
                if product!=tuple(characters[j][k] for j in range(2)):g[k,a,b]=0.
    error=float(np.max(abs(g-raw)))
    if error>1e-6*np.max(abs(raw)) or np.max(abs(g0-data['initial_gradient_cm']))>1e-4:
        raise ValueError('selection-rule restoration exceeds native numerical roundoff')
    return g,g0,dict(mode_irreps=labels,character_errors=errors,maximum_removed_gradient_cm=error,
        explanation='Exact C2v selection rules; every nonzero allowed coefficient retained.')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('campaign',type=Path)
    parser.add_argument('--budgets',type=int,nargs='+',default=[10,12,14,16,18,20,22])
    parser.add_argument('--weight-factor',type=float,default=3.)
    args=parser.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('run only on qualified Oracle compute host')
    set_num_threads(16)
    root=args.campaign;out=root/'thermofield_300K';out.mkdir(exist_ok=True)
    data=dict(np.load(root/'projected_A2/pyridine_A2_LVC.npz'))
    nuclear=dict(np.load(root/'fields/pyridine_three_state_tuning.npz'))
    g,g0,symmetry=symmetry_restore(data,nuclear);write(out/'symmetry_check.json',symmetry)
    f=data['frequencies_cm'];e=data['electronic_origin_cm'];mu=data['transition_dipoles_H20_au']
    gram=mu@mu.T;strength,rotation=np.linalg.eigh(gram)
    sources=rotation*np.sqrt(np.maximum(strength,0))[None,:]
    grid=np.arange(3.0*EV_CM,7.5*EV_CM+1,5.)
    analytic=analytic_harmonic_fc_profile(f,np.diag(e),np.diagonal(g,axis1=1,axis2=2),g0,np.diag(gram),300,grid)
    analytic_original=analytic_harmonic_fc_profile(f,np.diag(e),np.diagonal(data['linear_couplings_cm'],axis1=1,axis2=2),data['initial_gradient_cm'],np.diag(gram),300,grid)
    roundoff_change=float(np.trapz(abs(analytic-analytic_original),grid)/np.trace(gram))
    if roundoff_change>1e-7:raise ValueError('symmetry projection changes the VG reference')
    ft,et,gt,thermal=thermofield_parameters(f,e,g,g0,300)
    # Oscillators with identically zero coupling factor out of the thermal trace.
    active=np.any(gt!=0,axis=(1,2));ft=ft[active];gt=gt[active]
    importance=np.linalg.norm(gt,axis=(1,2))**2/ft**2
    weights=np.maximum(1,np.minimum(32,np.rint(1-args.weight_factor*np.log10(np.maximum(importance,1e-30))).astype(int)))
    np.savez(out/'common_parameters.npz',frequencies_cm=ft,origins_cm=et,gradients_cm=gt,weights=weights,
        electronic_sources=sources,grid_cm=grid,analytic_VG_per_cm=analytic)
    write(out/'parameters.json',dict(temperature_K=300,gaussian_sigma_cm=50,all_S0_modes=27,
        thermofield_oscillators=int(sum(active)),exact_spectator_oscillators=int(sum(~active)),
        MC_vertical_energies_ev=(np.diag(e)/EV_CM).tolist(),symmetry_reference_relative_L1_change=roundoff_change,
        field_sha256=hashlib.sha256((root/'projected_A2/pyridine_A2_LVC.npz').read_bytes()).hexdigest(),
        weight_factor=args.weight_factor,weights=weights.tolist(),DVR_included=False,direct_B1_B2_coupling_included=False))
    previous=None;reports=[]
    for budget in args.budgets:
        path=out/f'weighted{args.weight_factor:g}_B{budget}';path.mkdir(exist_ok=True)
        cache=path/'profiles.npz'
        if cache.exists():
            values=dict(np.load(cache));report=json.loads((path/'report.json').read_text())
        else:
            start=time.time();write(out/'status.json',dict(status='BUILDING_THERMOFIELD_HAMILTONIAN',budget=budget))
            h,info=weighted_thermofield_hamiltonian(ft,et,gt,weights,budget,maximum_states=60000000,maximum_bytes=64*1024**3)
            write(path/'basis.json',info)
            # The same weighted basis is used for the coupled calculation.
            print('BUILT',budget,info,flush=True)
            def status(value):
                print(json.dumps(dict(budget=budget,**value)),flush=True)
                write(out/'status.json',dict(status='STATIONARY_GAUSSIAN_QUADRATURE',budget=budget,**value))
            profile,checks=gaussian_lanczos_profile(h,sources,grid,maximum_steps=2400,
                checkpoint_steps=128,relative_l1_tolerance=1e-5,status_callback=status)
            del h
            uncoupled=gt.copy()
            for a in range(3):
                for b in range(3):
                    if a!=b:uncoupled[:,a,b]=0
            uncoupled_active=np.any(uncoupled!=0,axis=(1,2))
            h0,info0=weighted_thermofield_hamiltonian(ft[uncoupled_active],et,uncoupled[uncoupled_active],weights[uncoupled_active],budget,maximum_states=60000000,maximum_bytes=64*1024**3)
            vg,checks0=gaussian_lanczos_profile(h0,sources,grid,maximum_steps=2400,
                checkpoint_steps=128,relative_l1_tolerance=1e-5,status_callback=status)
            del h0
            values=dict(grid_cm=grid,coupled_per_cm=profile,uncoupled_per_cm=vg,analytic_VG_per_cm=analytic)
            np.savez(cache,**values)
            report=dict(budget=budget,basis=info,coupled_krylov=checks,uncoupled_krylov=checks0,
                uncoupled_analytic_relative_L1_error=float(np.trapz(abs(vg-analytic),grid)/np.trace(gram)),
                elapsed_seconds=time.time()-start)
            write(path/'report.json',report)
        difference=float(np.trapz(abs(values['coupled_per_cm']-previous),grid)/np.trace(gram)) if previous is not None else None
        report=dict(report,coupled_previous_basis_relative_L1_change=difference);reports.append(report)
        print('BASIS_CHECK',budget,difference,report['uncoupled_analytic_relative_L1_error'],flush=True)
        write(out/'convergence.json',reports)
        if (difference is not None and difference<.005 and report['uncoupled_analytic_relative_L1_error']<.005):
            np.savez(out/'qualified_profiles.npz',**values)
            write(out/'status.json',dict(status='SPECTRAL_BASIS_CONVERGENCE_OBSERVED',budget=budget,
                relative_L1_basis_change=difference,uncoupled_analytic_relative_L1_error=report['uncoupled_analytic_relative_L1_error']))
            return
        previous=values['coupled_per_cm']
    write(out/'status.json',dict(status='FURTHER_BASIS_REFINEMENT_REQUIRED',budget=args.budgets[-1]))


if __name__=='__main__':main()
