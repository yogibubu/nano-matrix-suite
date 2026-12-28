#!/usr/bin/env python3
"""Correct a verified fluorides reference-grid defect at the same fixed points.

The 51-point plan (7 training and 10 final controls per fluoride) is fixed
before execution. Original references and all completed checkpoints survive.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT)]+[str(p) for p in (ROOT/'packages').glob('*/src')]
from tools.validation.run_zaff_lanthanide_qualification import verified_host,digest
from matrix_core.calculation_launch import (CalculationResources,build_calculation_launch_plan,
    authorize_calculation_launch,write_calculation_authorization_bundle)


def acquire(source, controls, destination):
    verified_host();destination.mkdir(parents=True,exist_ok=True)
    original=json.loads((source/'acquisition-plan.json').read_text());final=json.loads((controls/'acquisition-plan.json').read_text())
    points=[]
    for case in original['cases']:
        if case['name'] not in ('LaF3','GdF3','LuF3'):continue
        other=next(c for c in final['cases'] if c['name']==case['name'])
        selected=[('training',case['points'][i]) for i in original['fixed_training_indices']]+[('validation',p) for p in other['points']]
        for index,(role,point) in enumerate(selected):
            previous=Path(point['input']);folder=destination/case['name']/f'p{index}';folder.mkdir(parents=True,exist_ok=True)
            text=previous.read_text().replace('%pal nprocs 4 end','%pal nprocs 1 end').replace('%maxcore 1500','%maxcore 6000')
            text=text.replace('%scf MaxIter 300 end','%scf MaxIter 300 end\n%method AngularGrid 7 IntAcc 7.0 GridPruning 0 end')
            path=folder/'point.inp'
            if path.exists() and path.read_text()!=text:raise ValueError('immutable fine-grid input changed')
            path.write_text(text)
            if not (folder/'point.gbw').exists():shutil.copy2(previous.with_suffix('.gbw'),folder/'point.gbw')
            points.append({'case':case['name'],'index':index,'role':role,'offset_angstrom':point['offset_angstrom'],
                'coordinates_angstrom':point['coordinates_angstrom'],'input':str(path),'input_sha256':digest(path),
                'wavefunction_parent':str(previous.with_suffix('.gbw')),'atomic_numbers':case['atomic_numbers'],
                'charge':case['charge'],'multiplicity':case['multiplicity'],'radius_angstrom':case['radius_angstrom']})
    assert len(points)==51
    plan={'schema':'matrix.zaff.fluoride_reference_grid_correction.v1','point_budget':51,'workers':24,
        'processes_per_job':1,'threads_per_job':1,'memory_per_job_gb':6.,'new_geometry_selection':False,
        'orca_executable':original['orca_executable'],'reference_method':original['method']+'; unpruned AngularGrid 7, IntAcc 7.0',
        'spf_degree_selection':'MINIMUM_TRAINING_E_G_CURVATURE_CROSS_VALIDATION','training_indices':list(range(7)),
        'validation_indices':list(range(7,17)),'curvature_stencils':[[9,13,14],[10,15,16]],'points':points}
    target=destination/'acquisition-plan.json';serialized=json.dumps(plan,indent=2,sort_keys=True)+'\n'
    if target.exists() and target.read_text()!=serialized:raise ValueError('immutable fine-grid plan changed')
    target.write_text(serialized)
    def run(point):
        verified_host();path=Path(point['input']);folder=path.parent;output=folder/'point.out';checkpoint=folder/'completed.json'
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_text())
            if saved['input_sha256']!=digest(path) or saved['output_sha256']!=digest(output) or saved['engrad_sha256']!=digest(folder/'point.engrad'):raise ValueError('fine-grid checkpoint mismatch')
            return saved
        command=[plan['orca_executable'],str(path)]
        launch=build_calculation_launch_plan(backend='ORCA-6.1.1/fixed-fluoride-reference-grid-correction',input_path=path,command=command,
            resources=CalculationResources(process_count=1,threads_per_process=1,memory_per_job_gb=6.,concurrent_jobs=24),workdir=folder)
        authorization=authorize_calculation_launch(launch,approved_plan_sha256=launch.sha256,authorized_by='user: refine priors into qualified parameters; same fixed reference geometries')
        write_calculation_authorization_bundle(folder/'launch-authorization.json',launch,authorization)
        with output.open('w') as stream:
            result=subprocess.run(command,cwd=folder,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=stream,stderr=subprocess.STDOUT,timeout=1800)
        if result.returncode or 'ORCA TERMINATED NORMALLY' not in output.read_text() or not (folder/'point.engrad').exists():raise RuntimeError('fine-grid electronic job failed: '+str(path))
        record={'completed':True,'input_sha256':digest(path),'output_sha256':digest(output),'engrad_sha256':digest(folder/'point.engrad'),'host':verified_host()}
        checkpoint.write_text(json.dumps(record,indent=2)+'\n');print(point['case'],point['index'],'COMPLETED',flush=True)
        return record
    with ThreadPoolExecutor(max_workers=24) as pool:records=list(pool.map(run,points))
    (destination/'acquisition-status.json').write_text(json.dumps(records,indent=2)+'\n')
    return plan


def certify(source, destination, library_path):
    import re
    import numpy as np
    from matrix_architect.lanthanide_refinement import refine_lanthanide_spf_parameters
    from matrix_architect.lanthanide_qualification import model_fingerprint,qualify_lanthanide_radial_channel
    from matrix_zaff.seed_runtime import evaluate_zaff_seed_model
    plan=json.loads((destination/'acquisition-plan.json').read_text())
    design={'schema':'matrix.zaff.fluoride_fine_grid_fit_design.v1','source_plan_sha256':digest(destination/'acquisition-plan.json'),
        'training_indices':plan['training_indices'],'validation_indices':plan['validation_indices'],'curvature_stencils':plan['curvature_stencils'],
        'degree_selection':plan['spf_degree_selection'],'degrees':[4,6,8],'final_control_values_used_for_fit':0}
    target=destination/'fit-plan.json';text=json.dumps(design,indent=2,sort_keys=True)+'\n'
    if target.exists() and target.read_text()!=text:raise ValueError('immutable fine-grid fitting design changed')
    target.write_text(text)
    def observations(points):
        energies=[];gradients=[];fingerprints=[];spins=[]
        for point in points:
            folder=Path(point['input']).parent;record=json.loads((folder/'completed.json').read_text())
            if not record['completed'] or record['input_sha256']!=digest(point['input']) or record['output_sha256']!=digest(folder/'point.out') or record['engrad_sha256']!=digest(folder/'point.engrad'):raise ValueError('fine-grid independent electronic checkpoint mismatch')
            rows=[r.strip() for r in (folder/'point.engrad').read_text().splitlines() if r.strip() and not r.startswith('#')]
            if int(rows[0])!=4:raise ValueError('fine-grid atomic count mismatch')
            nuclei=np.asarray([[float(x) for x in line.split()] for line in rows[14:]])
            np.testing.assert_array_equal(nuclei[:,0],point['atomic_numbers'])
            np.testing.assert_allclose(nuclei[:,1:]*.529177210903,point['coordinates_angstrom'],atol=1e-7,rtol=0)
            energies.append(float(rows[1]));gradients.append(np.asarray([float(x) for x in rows[2:14]]).reshape(4,3).tolist())
            fingerprints.append(hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest())
            values=re.findall(r'Expectation value of <S\*\*2>\s*:\s*([-+\d.]+)',(folder/'point.out').read_text())
            spins.append(float(values[-1]) if values else 0.)
        return energies,gradients,fingerprints,spins
    frozen={}
    for case in ('LaF3','GdF3','LuF3'):
        folder=destination/case;points=[p for p in plan['points'] if p['case']==case and p['role']=='training']
        energies,gradients,fingerprints,spins=observations(points)
        radius=points[0]['radius_angstrom'];direction=np.asarray(points[0]['coordinates_angstrom'])/radius
        spin=(points[0]['multiplicity']-1)/2;ideal=spin*(spin+1)
        reference={'coordinates_angstrom':[p['coordinates_angstrom'] for p in points],'offsets_angstrom':[p['offset_angstrom'] for p in points],
            'energies_hartree':energies,'gradients_hartree_per_bohr':gradients,'source_fingerprints':fingerprints,
            'direction_dxyz_bohr_dR_bohr':direction.tolist(),'center_index':0,'minus_step_index':1,'plus_step_index':2,
            'selection_policy':'FIXED_GEOMETRIC_DESIGN_NO_ZAFF_SELECTION','fit_points':0,'electronic_converged':True,
            'spin_state_accepted':all(abs(s-ideal)<=.05 for s in spins),'spin_squared_ideal':ideal,'method':plan['reference_method']}
        parent=json.loads((source/case/'refined-zaff-cm5-model.json').read_text());model_path=folder/'refined-model.json';record_path=folder/'fit.json'
        if model_path.exists() and record_path.exists():
            model=json.loads(model_path.read_text());record=json.loads(record_path.read_text())
            if model_fingerprint(model)!=record['candidate_model_sha256'] or model_fingerprint(parent)!=record['parent_model_sha256']:raise ValueError('fine-grid fit checkpoint mismatch')
        else:
            model,record=refine_lanthanide_spf_parameters(parent,reference,training_indices=list(range(7)),selection='minimum_training_cv')
            model_path.write_text(json.dumps(model,indent=2,sort_keys=True)+'\n');record_path.write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
        frozen[case]=(model,reference)
        print(case,'FROZEN_FROM_TRAINING_ONLY',record['selected_degree'],flush=True)
    library=json.loads(library_path.read_text())
    for case,(model,reference) in frozen.items():
        points=[p for p in plan['points'] if p['case']==case and p['role']=='validation']
        energies,gradients,fingerprints,spins=observations(points)
        reference['coordinates_angstrom'].extend(p['coordinates_angstrom'] for p in points);reference['offsets_angstrom'].extend(p['offset_angstrom'] for p in points)
        reference['energies_hartree'].extend(energies);reference['gradients_hartree_per_bohr'].extend(gradients);reference['source_fingerprints'].extend(fingerprints)
        reference['spin_state_accepted'] &= all(abs(s-reference['spin_squared_ideal'])<=.05 for s in spins)
        reference['curvature_validation_stencils']=plan['curvature_stencils']
        certificate=qualify_lanthanide_radial_channel(model,reference,validation_indices=plan['validation_indices'])
        xyz=np.asarray(reference['coordinates_angstrom'][0]);direction=np.asarray(reference['direction_dxyz_bohr_dR_bohr']);radius=points[0]['radius_angstrom']
        curvatures=[]
        for offset in np.linspace(-.105,.105,65):
            value=evaluate_zaff_seed_model(model,xyz+offset*direction,hessian=True)
            curvatures.append(float(direction.ravel()@value.hessian_hartree_per_bohr2@direction.ravel()))
        certificate['checks']['finite_domain_positive_radial_curvature']=bool(np.all(np.isfinite(curvatures)) and min(curvatures)>0.)
        certificate['passed']=bool(all(certificate['checks'].values()));certificate['status']='QUALIFIED_FOR_DECLARED_RADIAL_CHANNEL' if certificate['passed'] else 'FAILED_INDEPENDENT_ELECTRONIC_CONTROLS'
        certificate.update(case=case,qualified_radius_interval_angstrom=[radius-.105,radius+.105],reference_radius_angstrom=radius,
            shape_audit_grid_count=65,minimum_shape_audit_radial_curvature_hartree_per_bohr2=min(curvatures),
            fit_plan_sha256=digest(target),reference_grid='UNPRUNED_ANGULAR7_INTACC7')
        record={'model':model,'reference':reference,'qualification':certificate}
        (destination/case/'qualified-record.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
        library['cases'][case]=record
        print(case,certificate['status'],'E',certificate['maximum_relative_energy_error_hartree'],'G',certificate['maximum_projected_gradient_error_hartree_per_bohr'],'H',certificate['radial_curvature_error_hartree_per_bohr2'],'Cartesian',certificate['maximum_cartesian_gradient_error_hartree_per_bohr'],flush=True)
    library['qualified_count']=sum(r['qualification']['passed'] for r in library['cases'].values())
    library['reference_method']='PBE0/RIJONX/ZORA; SARC-ZORA-TZVP(Ln), ZORA-def2-TZVP(ligands); VeryTightSCF; fluorides use unpruned AngularGrid7/IntAcc7, chlorides DEFGRID3'
    library['source_fine_grid_plan_sha256']=digest(destination/'acquisition-plan.json')
    (destination/'qualified-library.json').write_text(json.dumps(library,indent=2,sort_keys=True)+'\n')
    return library

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('source',type=Path);parser.add_argument('controls',type=Path);parser.add_argument('destination',type=Path)
    parser.add_argument('--certify',action='store_true');parser.add_argument('--library',type=Path)
    args=parser.parse_args();verified_host()
    if args.certify:
        if args.library is None:raise ValueError('existing compiled library required')
        certify(args.source.resolve(),args.destination.resolve(),args.library.resolve())
    else:acquire(args.source.resolve(),args.controls.resolve(),args.destination.resolve())
if __name__=='__main__':main()
