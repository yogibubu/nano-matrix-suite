"""Native LOCK diagnostic of an archived water-exchange analytic torsion.

Consumes the saved analytic potential, not new QM. The path and full molecular
mass metric retain the archived geometry variation. This one-path diagnostic
does not qualify a coupled intrinsic-H/water PES or supply SE corrections.
"""
import argparse
from dataclasses import asdict,replace
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--grid',type=int,default=128)
    parser.add_argument('--lam-states',type=int,default=32)
    args=parser.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    from scipy.signal import resample
    from matrix_gaussian import read_gaussian_fchk
    from matrix_dvr.lam_metric import (lam_rotation_surface_from_cartesian_grid,
        _geometric_potential,ROTATIONAL_FACTOR_MHZ_AMU_ANGSTROM2)
    from matrix_rovib.lam_rotation import solve_lam_rotation,write_lam_rotation_surface
    if args.grid%2 or args.grid<32:raise ValueError('Even periodic grid required')
    src=args.source.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    fit=json.loads((src/'torsion_potential_fit.json').read_text())
    audit=json.loads((src/'torsion_path_audit.json').read_text())
    if audit['hydrogen_exchange_closure_A']>1e-8:
        raise ValueError('Source path does not implement water-H exchange')
    request=dict(source=str(src),reference_sha256=sha(args.reference),
        potential_sha256=sha(src/'torsion_potential_fit.json'),path_sha256=sha(src/'torsion_path.npz'),
        driver_sha256=sha(__file__),grid=args.grid,lam_states=args.lam_states,
        host=os.uname().nodename,new_QM=0,diagnostic_only=True,final_DeltaVib_ready=False)
    path=out/'request.json'
    if path.exists() and json.loads(path.read_text())!=request:raise ValueError('Changed diagnostic checkpoint')
    path.write_text(json.dumps(request,indent=2)+'\n')
    old=np.load(src/'torsion_path.npz');phi=old['phi_rad'];x=old['coordinates_A']
    if abs(phi[-1]-phi[0]-2*np.pi)>1e-10 or abs(x[-1]-x[0]).max()>1e-8:
        raise ValueError('Complete closed path required')
    q=phi[0]+2*np.pi*np.arange(args.grid)/args.grid
    x=resample(x[:-1],args.grid,axis=0)
    mass=np.array(read_gaussian_fchk(args.reference).masses_amu)
    x-=np.einsum('i,qia->qa',mass,x)[:,None,:]/mass.sum()
    permutation=np.arange(len(mass));permutation[[6,8]]=permutation[[8,6]]
    exchange_error=float(abs(np.roll(x,args.grid//2,axis=0)-x[:,permutation]).max())
    if exchange_error>1e-8:raise ValueError('Resampled path lost exchange identity')
    inertia=np.eye(3)*np.einsum('i,ia,ia->',mass,x[0],x[0])-np.einsum('i,ia,ib->ab',mass,x[0],x[0])
    _,axes=np.linalg.eigh(inertia)
    if np.linalg.det(axes)<0:axes[:,-1]*=-1
    x=x@axes
    coef=np.array(fit['coefficients_cm1']);n=(len(coef)-1)//2
    potential=coef[0]+sum(coef[k]*np.cos(2*k*q)+coef[n+k]*np.sin(2*k*q) for k in range(1,n+1))
    potential-=potential.min();cm=29979.2458
    surface=lam_rotation_surface_from_cartesian_grid((q,),potential*cm,mass,x,
        periodic=(True,),labels=('water_exchange_angle',),align=False,include_geometric_potential=False,
        torsional_symmetry_order=2,nuclear_spin_weights=(1.,3.),
        metadata=dict(diagnostic_only=True,source_path=str(src/'torsion_path.npz'),
            frame='One fixed proper rotation into reference principal axes; no moving-frame differentiation',
            excluded='Intrinsic-H coupled DVR, transverse relaxation/ZPE and hyperfine Hamiltonian'))
    # Reynolds projection removes roundoff only after independent geometry
    # exchange closure and a strict pre-projection metric audit.
    replacements={};projection={}
    for name in ('potential_MHz','F_MHz','rho','R_MHz'):
        values=np.asarray(getattr(surface,name));shift=np.roll(values,args.grid//2,axis=0)
        relative=float(abs(values-shift).max()/max(1.,abs(values).max()))
        if relative>1e-9:raise ValueError('Physical field violates exchange translation: '+name)
        projection[name]=relative;replacements[name]=.5*(values+shift)
    surface=replace(surface,**replacements)
    # Construct the measure completion from the audited symmetry-preserving
    # metric, before taking its volume derivatives. Differentiating roundoff
    # in an unsymmetrized metric would amplify it with the grid wave number.
    factor=ROTATIONAL_FACTOR_MHZ_AMU_ANGSTROM2
    geometric=_geometric_potential((q,),(True,),factor*np.linalg.inv(surface.R_MHz),
        factor*np.linalg.inv(surface.F_MHz),surface.F_MHz)
    surface=replace(surface,geometric_potential_MHz=geometric)
    write_lam_rotation_surface(out/'LOCK_surface.npz',surface)
    result=solve_lam_rotation(surface,j_values=range(6),lam_state_count=args.lam_states,
        primitive_basis='fourier',workers=1)
    levels=[asdict(level) for block in result.blocks.values() for level in block.levels]
    selected={}
    for J,block in result.blocks.items():
        for sector in (0,1):
            candidates=[l for l in block.levels if l.symmetry_sector==sector and l.Ka==0 and l.Kc==J]
            if not candidates:raise ValueError('Missing assigned Ka=0 state')
            selected[J,sector]=min(candidates,key=lambda l:l.energy_MHz)
    transitions=[]
    for J in range(1,6):
        frequencies=[selected[J,s].energy_MHz-selected[J-1,s].energy_MHz for s in (0,1)]
        transitions.append(dict(J_upper=J,Ka_upper=0,Kc_upper=J,J_lower=J-1,Ka_lower=0,Kc_lower=J-1,
            exchange_even_frequency_MHz=frequencies[0],exchange_odd_frequency_MHz=frequencies[1],
            even_minus_odd_MHz=frequencies[0]-frequencies[1],
            minimum_parent_purity=min(selected[J,s].parent_purity for s in (0,1))))
    report=dict(**request,geometry_exchange_error_A=exchange_error,
        potential_provenance=fit.get('source','Archived revDSD electronic Fourier fit'),
        preprojection_metric_exchange_relative_errors=projection,
        zero_J_odd_minus_even_gap_cm=(selected[0,1].energy_MHz-selected[0,0].energy_MHz)/cm,
        J1_even_minus_odd_B_plus_C_MHz=transitions[0]['even_minus_odd_MHz'],
        transitions=transitions,levels=levels,hermiticity_error_MHz=result.hermiticity_error_MHz,
        interpretation='Exchange even/odd labels do not yet assign experimental A/B. Transition splittings are distinct from the zero-J gap.',
        scope='Declared archived water path and analytic potential only; no full transverse or three-intrinsic-H quantum dynamics')
    np.savez_compressed(out/'states.npz',energies_MHz=result.basis.energies_MHz,vectors=result.basis.vectors,
        symmetry_sectors=result.basis.symmetry_sectors,q=q,geometry_A=x,potential_cm=potential)
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('levels','transitions')}))


if __name__=='__main__':main()
