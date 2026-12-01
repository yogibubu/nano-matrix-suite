#!/usr/bin/env python3
"""Numerical qualification of the installed std2/LINK/APOC bridge.

Run explicitly: python tools/qualification/qualify_std2_geometry.py
  --workdir /absolute/new-directory --output report.json [--quick]
All wavefunctions are reconverged. This command authorizes only its bounded
qualification workload, not later production calculations.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys

import numpy as np

from matrix_core import CalculationResources, authorize_calculation_launch, write_calculation_authorization_bundle
from matrix_core.calculation_launch import build_calculation_launch_plan, CALCULATION_AUTHORIZATION_BUNDLE_ENV
from matrix_apoc import follow_excited_state
from matrix_link import STD2Settings, prepare_std2_geometry, run_std2_geometry
from matrix_link.std2_geometry import STD2GeometrySession, BOHR_TO_ANGSTROM
from matrix_link.scan import QMScanBackend, ScanPoint


def geometry_file(root, label, atoms, coordinates):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_smith import write_gicforge_build_sections
    xyz = root / f'{label}.xyz'
    xyz.write_text(f'{len(atoms)}\nstd2 qualification\n' + ''.join(
        f'{atom} {x:.12f} {y:.12f} {z:.12f}\n' for atom,(x,y,z) in zip(atoms,coordinates,strict=True)))
    xyzin = xyz.with_suffix('.xyzin')
    preprocess_to_enriched_xyz(xyz,xyzin,cartesian_symmetrization='retain')
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin,symmetrize=True,sycart=True)
    return xyzin


def qualify(root, resources, quick):
    reference = {'backend':'pyscf','method':'HF','basis':'sto-3g'}
    water = (('O','H','H'),np.array([[0.,0.,0.],[0.,.78,.57],[0.,-.78,.57]]),1)
    radical = (('N','H','H'),water[1].copy(),2)
    cases = [('water-stda',water,'stda',None),('NH2-stda',radical,'stda',None)]
    if not quick:
        cases += [('water-stddft',water,'stddft',None),('NH2-stddft',radical,'stddft',None),
                  ('water-xstda',water,'xstda',None),('water-xstddft',water,'xstddft',None),
                  ('water-CAM-xstda',water,'xstda','CAMB3LYP')]
    results=[]
    for label,(atoms,coordinates,multiplicity),method,preset in cases:
        config = reference if preset is None else {**reference,'method':'CAM-B3LYP','reference':'RKS'}
        settings = STD2Settings(3,method,1. if preset is None else None,preset,60.)
        backend = QMScanBackend(name='std2',std2_contract={'settings':vars(settings),'reference':config},
            electronic_state=1,gradient_mode='hybrid',processors=resources.threads_per_process,
            memory_gb=resources.memory_per_job_gb,multiplicity=multiplicity,numerical_gradient_step_bohr=.02)
        session = STD2GeometrySession(atoms,backend,root/label)
        point = session.evaluate(ScanPoint(index=0,displacement=0.,coordinates_angstrom=coordinates))
        assert session.reference is None, 'derivative branches advanced the APOC reference'
        session.accept(point)
        anchor = session.reference
        gradient = point.gradient_hartree_per_bohr
        indices = [coordinates.size-1] if quick else list(range(coordinates.size))
        finite=[]
        for index in indices:
            energies=[]
            for sign in (1,-1):
                displaced = coordinates.reshape(-1).copy()
                displaced[index] += sign*.01*BOHR_TO_ANGSTROM
                e,_,state,_ = session._point(displaced.reshape(coordinates.shape),
                    root/label/f'energy-oracle-{index}-{sign}',reference=anchor)
                energies.append(e+state[1].energy_hartree)
            finite.append((energies[0]-energies[1])/.02)
        assert session.reference is anchor
        error = float(np.max(np.abs(np.asarray(finite)-gradient[indices])))
        translation = float(np.max(np.abs(gradient.reshape(-1,3).sum(axis=0))))
        state = anchor[1]
        phased = replace(state,state_id=1001,transition_density_ao=-state.transition_density_ao,
            transition_density_spin_ao=tuple(-value for value in state.transition_density_spin_ao))
        _,match=follow_excited_state(state,[phased],anchor[0].overlap_ao)
        record={'case':label,'energy_hartree':point.energy_hartree,'gradient_max_error_hartree_per_bohr':error,
            'gradient_translation_residual':translation,'gradient_fd_step_bohr':.02,'energy_oracle_step_bohr':.01,
            'minimum_branch_overlap':min(item['overlap'] for item in point.execution['std2_gradient_branches']),
            'spin_channels':len(anchor[0].mo_coefficients),'rephased_overlap':match.overlap,
            'phase':match.phase,'passed':error<3e-4 and translation<3e-4 and abs(match.overlap-1)<1e-10}
        results.append(record)
        print(json.dumps(record),flush=True)
    optimizations=[]
    hessians={}
    if not quick:
        molecules=[('LiH',('Li','H'),np.array([[0.,0.,0.],[0.,0.,2.]]),1),
                   ('NH2',radical[0],radical[1],2)]
        for label,atoms,coordinates,multiplicity in molecules:
            xyzin=geometry_file(root,label,atoms,coordinates)
            plan=prepare_std2_geometry(xyzin,root/f'{label}-optimization',settings=STD2Settings(3,exact_exchange=1.,energy_window_ev=60.),
                reference=reference,target_state_id=1,resources=resources,coordinate_kind='sycart',maximum_steps=30,
                multiplicity=multiplicity)
            result=run_std2_geometry(plan,launch_authorization=authorize_calculation_launch(plan,
                approved_plan_sha256=plan.sha256,authorized_by='explicit-std2-qualification'))
            optimizations.append({'case':label,'converged':result['converged'],'steps':result['optimization_steps'],
                'final_energy_hartree':result['final_energy_hartree'],'final_gradient_inf_norm':result['final_gradient_inf_norm'],
                'frequencies_cm-1':result['final_frequencies_cm-1'],
                'passed':bool(result['converged'] and result['final_hessian_index']==0 and result['final_gradient_inf_norm']<4.5e-4)})
            print(json.dumps(optimizations[-1]),flush=True)
            if label=='LiH':
                fine=json.loads(Path(result['final_cartesian_hessian']).read_text())
                hessians['fine_artifact']=fine
                hessians['fine_matrix']=fine['hessian']
                hessians['coordinates']=result['final_coordinates_angstrom']
        atoms=('Li','H');coordinates=np.asarray(hessians['coordinates'])
        xyzin=geometry_file(root,'LiH-hessian-center',atoms,coordinates)
        plan=prepare_std2_geometry(xyzin,root/'LiH-hessian-coarse',settings=STD2Settings(3,exact_exchange=1.,energy_window_ev=60.),
            reference=reference,target_state_id=1,resources=resources,coordinate_kind='sycart',operation='hessian',hessian_step_bohr=.02)
        coarse=run_std2_geometry(plan,launch_authorization=authorize_calculation_launch(plan,
            approved_plan_sha256=plan.sha256,authorized_by='explicit-std2-qualification'))
        h_fine=np.asarray(hessians['fine_matrix']);h_coarse=np.asarray(coarse['hessian_hartree_per_bohr2'])
        # Independent directional curvature from reconverged total energies.
        backend=QMScanBackend(name='std2',std2_contract={'settings':vars(STD2Settings(3,exact_exchange=1.,energy_window_ev=60.)),'reference':reference},
            electronic_state=1,gradient_mode='hybrid',processors=resources.threads_per_process,memory_gb=resources.memory_per_job_gb)
        session=STD2GeometrySession(atoms,backend,root/'LiH-curvature-oracle')
        e0=session.evaluate(ScanPoint(index=0,displacement=0.,coordinates_angstrom=coordinates),('energy',))
        session.accept(e0)
        direction=np.zeros_like(coordinates);direction[1]=coordinates[1]-coordinates[0];direction/=np.linalg.norm(direction)
        energies=[]
        for sign in (1,-1):
            e,_,state,_=session._point(coordinates+sign*.04*BOHR_TO_ANGSTROM*direction,
                root/f'LiH-curvature-{sign}',reference=session.reference)
            energies.append(e+state[1].energy_hartree)
        energy_curvature=(sum(energies)-2*e0.energy_hartree)/(.04**2)
        gradient_curvature=float(direction.reshape(-1)@h_coarse@direction.reshape(-1))
        step_change=float(np.max(np.abs(h_fine-h_coarse)))
        hessian_record={'fine_step_bohr':.01,'coarse_step_bohr':.02,'energy_oracle_step_bohr':.04,
            'maximum_step_change_hartree_per_bohr2':step_change,
            'energy_oracle_curvature':energy_curvature,'gradient_difference_curvature':gradient_curvature,
            'curvature_absolute_error':abs(energy_curvature-gradient_curvature),
            'symmetry_error':float(np.max(np.abs(h_coarse-h_coarse.T))),
            'passed':step_change<.01 and abs(energy_curvature-gradient_curvature)<.003}
        print(json.dumps(hessian_record),flush=True)
    else:hessian_record=None
    return {'cases':results,'optimizations':optimizations,'hessian':hessian_record,
            'passed':all(item['passed'] for item in results+optimizations) and (hessian_record is None or hessian_record['passed'])}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--quick',action='store_true');parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--memory-gb',type=float,default=2)
    args=parser.parse_args();root=args.workdir.expanduser().resolve();root.mkdir(parents=True,exist_ok=False)
    resources=CalculationResources(1,args.threads,args.memory_gb)
    request=root/'qualification.json';request.write_text(json.dumps({'quick':args.quick,'resources':vars(resources)})+'\n')
    plan=build_calculation_launch_plan(backend='std2-qualification',input_path=request,workdir=root,
        command=(sys.executable,str(Path(__file__).resolve())),resources=resources)
    authorization=authorize_calculation_launch(plan,approved_plan_sha256=plan.sha256,authorized_by='explicit-std2-qualification')
    bundle=write_calculation_authorization_bundle(root/'authorization.json',plan,authorization)
    previous=os.environ.get(CALCULATION_AUTHORIZATION_BUNDLE_ENV)
    os.environ[CALCULATION_AUTHORIZATION_BUNDLE_ENV]=str(bundle)
    try:report=qualify(root,resources,args.quick)
    finally:
        if previous is None:os.environ.pop(CALCULATION_AUTHORIZATION_BUNDLE_ENV,None)
        else:os.environ[CALCULATION_AUTHORIZATION_BUNDLE_ENV]=previous
    executable=shutil.which('std2') or os.environ.get('MATRIX_STD2_EXE')
    report.update({'schema':'matrix.std2.geometry_qualification.v1','timestamp_utc':datetime.now(timezone.utc).isoformat(),
        'platform':platform.platform(),'hostname':platform.node(),'quick':args.quick,
        'executable_sha256':hashlib.sha256(Path(executable).read_bytes()).hexdigest()})
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    print('PASS' if report['passed'] else 'FAIL',str(args.output),flush=True)
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
