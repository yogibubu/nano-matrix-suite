#!/usr/bin/env python3
"""Finite, resumable independent ORCA panel for frozen La/Gd/Lu ZAFF seeds.

No adaptive point selection or fitting. A completed input/output is immutable.
All electronic execution and geometry evaluation require a verified compute host.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)] + [str(p) for p in sorted((ROOT/'packages').glob('*/src'))]
SCHEMA = 'matrix.zaff.lanthanide_electronic_panel.v1'
# Fixed geometric design, independent of the ZAFF field. All radii are angstrom.
CASES = tuple((metal, z, multiplicity, ligand, lz, radius)
    for metal, z, multiplicity, rf, rc in [('La',57,1,2.20,2.75),('Gd',64,8,2.10,2.65),('Lu',71,1,2.00,2.55)]
    for ligand,lz,radius in [('F',9,rf),('Cl',17,rc)])
OFFSETS = (0., -.005, .005, -.12, .12)

def verified_host():
    if platform.system() == 'Darwin':
        if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip() != 'Mac Studio di Vincenzo':
            raise RuntimeError('scientific work requires MAC-STUDIO or Oracle')
    elif socket.gethostname() != 'oracle.sns.it':
        raise RuntimeError('scientific work requires MAC-STUDIO or Oracle')
    return socket.gethostname()

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def fixed_coordinates(radius):
    return [[0.,0.,0.]] + [[radius*math.cos(2*math.pi*i/3),radius*math.sin(2*math.pi*i/3),0.] for i in range(3)]

def prepare(destination, orca, *, refinement_reference=False, curvature_controls=False, final_controls=False):
    verified_host()
    offsets=(0.,-.005,.005,-.12,.12,-.09,-.06,-.03,.03,.06,.09) if refinement_reference else OFFSETS
    if curvature_controls:offsets=(-.035,-.025,.025,.035)
    if final_controls:offsets=(-.105,-.075,-.045,.045,.075,.105,-.050,-.040,.040,.050)
    method='PBE0/RIJONX/ZORA; SARC-ZORA-TZVP(Ln), ZORA-def2-TZVP(ligands), SARC/J; DEFGRID3; VeryTightSCF' if refinement_reference or curvature_controls or final_controls else 'PBE0/RIJCOSX/ZORA; SARC-ZORA-TZVP(Ln), ZORA-def2-TZVP(ligands), SARC/J; DEFGRID3; TightSCF'
    plan={'schema':SCHEMA,'design':'FIXED_D3H_RADIAL_NO_ZAFF_SELECTION','method':method,
        'maximum_electronic_points':len(CASES)*len(offsets),'concurrent_channels':6,'mpi_processes_per_job':4,'threads_per_process':1,'maxcore_mb_per_process':1500,
        'finite_difference_step_angstrom':.005,'control_offsets_angstrom':[-.12,.12], 'fit_points':0,'spin_orbit':False,'refinement_reference':refinement_reference,'independent_curvature_controls':curvature_controls,'final_independent_controls':final_controls,
        'fixed_training_indices':([0,1,2,5,6,9,10] if refinement_reference else []),
        'fixed_validation_indices':([3,4,7,8] if refinement_reference else list(range(len(offsets)))),
        'scope':'Gas-phase neutral LaF3/GdF3/LuF3 and chlorides; one fixed scalar-relativistic spin state and symmetric radial channel only',
        'orca_executable':str(orca.resolve()),'cases':[]}
    for metal,z,mult,ligand,lz,radius in CASES:
        name=metal+ligand+'3'; points=[]
        for i,offset in enumerate(offsets):
            directory=destination/name/f'p{i}';directory.mkdir(parents=True,exist_ok=True)
            xyz=fixed_coordinates(radius+offset)
            geometry='\n'.join(f'{atom} '+ ' '.join(f'{v:.15f}' for v in vector) for atom,vector in zip([metal]+[ligand]*3,xyz))
            text=f'! PBE0 RIJCOSX ZORA ZORA-def2-TZVP SARC/J TightSCF DEFGRID3 EnGrad Hirshfeld\n%pal nprocs 4 end\n%maxcore 1500\n%scf MaxIter 300 end\n%basis NewGTO {metal} "SARC-ZORA-TZVP" end end\n* xyz 0 {mult}\n{geometry}\n*\n'
            if refinement_reference or curvature_controls or final_controls:
                text=text.replace('RIJCOSX','RIJONX NOCOSX').replace('TightSCF','VeryTightSCF')
            source=directory/'point.inp'
            if source.exists() and source.read_text()!=text:raise RuntimeError('immutable electronic input differs: '+str(source))
            source.write_text(text)
            points.append({'index':i,'offset_angstrom':offset,'coordinates_angstrom':xyz,'input':str(source.resolve()),'input_sha256':digest(source)})
        plan['cases'].append({'name':name,'atomic_numbers':[z]+[lz]*3,'symbols':[metal]+[ligand]*3,'multiplicity':mult,'charge':0,'radius_angstrom':radius,'points':points})
    path=destination/'acquisition-plan.json'; serialized=json.dumps(plan,indent=2,sort_keys=True)+'\n'
    if path.exists():
        previous=json.loads(path.read_text())
        expected=dict(plan)
        # Earlier plans predate the optional independent-curvature panel flag.
        # Its absent value is False; keep the original bytes and fingerprint.
        if 'independent_curvature_controls' not in previous and not expected['independent_curvature_controls']:
            expected.pop('independent_curvature_controls')
        if 'final_independent_controls' not in previous and not expected['final_independent_controls']:
            expected.pop('final_independent_controls')
        if previous!=expected:raise RuntimeError('immutable panel plan changed')
        return previous
    path.write_text(serialized)
    return plan

def acquire(plan, destination):
    from matrix_core.calculation_launch import (CalculationResources,build_calculation_launch_plan,authorize_calculation_launch,write_calculation_authorization_bundle)
    def channel(case):
        status=[]
        for point in case['points']:
            verified_host()
            source=Path(point['input']); directory=source.parent
            assert digest(source)==point['input_sha256']
            output=directory/'point.out';checkpoint=directory/'completed.json'
            if checkpoint.exists():
                saved=json.loads(checkpoint.read_text())
                if saved['input_sha256']!=digest(source) or saved['output_sha256']!=digest(output):raise RuntimeError('checkpoint fingerprint mismatch')
                status.append({'point':point['index'],'status':'RESUMED_COMPLETED'});continue
            # Reuse the center's wavefunction, or an unfinished point's own checkpoint.
            center=destination/case['name']/'p0/point.gbw'
            if point['index'] and not (directory/'point.gbw').exists() and center.exists():shutil.copy2(center,directory/'point.gbw')
            command=[plan['orca_executable'],str(source)]
            launch=build_calculation_launch_plan(backend='ORCA-6.1.1/La-Lu-fixed-panel',input_path=source,command=command,
                resources=CalculationResources(process_count=4,threads_per_process=1,memory_per_job_gb=6.,concurrent_jobs=6),workdir=directory)
            authorization=authorize_calculation_launch(launch,approved_plan_sha256=launch.sha256,authorized_by='user: procedi con tutti e 4 i punti; fixed finite qualification panel')
            write_calculation_authorization_bundle(directory/'launch-authorization.json',launch,authorization)
            env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
            with output.open('w') as stream:
                result=subprocess.run(command,cwd=directory,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=1800)
            completed=result.returncode==0 and 'ORCA TERMINATED NORMALLY' in output.read_text(errors='replace') and (directory/'point.engrad').exists()
            record={'input_sha256':digest(source),'output_sha256':digest(output),'host':socket.gethostname(),'returncode':result.returncode,'completed':completed}
            if not completed:
                (directory/'failed.json').write_text(json.dumps(record,indent=2)+'\n')
                return {'case':case['name'],'status':'ELECTRONIC_FAILURE','point':point['index']}
            record['engrad_sha256']=digest(directory/'point.engrad')
            checkpoint.write_text(json.dumps(record,indent=2)+'\n')
            print(case['name'],point['index'],'COMPLETED',flush=True)
            status.append({'point':point['index'],'status':'COMPLETED'})
        return {'case':case['name'],'status':'COMPLETE','points':status}
    with ThreadPoolExecutor(max_workers=6) as pool:results=list(pool.map(channel,plan['cases']))
    (destination/'acquisition-status.json').write_text(json.dumps(results,indent=2)+'\n')
    return all(r['status']=='COMPLETE' for r in results)

def analyze(plan, destination):
    import re
    import numpy as np
    from matrix_architect.lanthanide_qualification import qualify_lanthanide_radial_channel
    from matrix_architect.seed_compiler import compile_zaff_seed_model
    from matrix_qm.population import cm5_charges_from_hirshfeld
    reports=[]
    for case in plan['cases']:
        outputs=[]; energies=[]; gradients=[]; fingerprints=[]; spin_values=[]
        for point in case['points']:
            directory=Path(point['input']).parent
            saved=json.loads((directory/'completed.json').read_text())
            if not saved['completed'] or saved['input_sha256']!=digest(point['input']) or saved['output_sha256']!=digest(directory/'point.out') or saved['engrad_sha256']!=digest(directory/'point.engrad'):raise RuntimeError('electronic checkpoint/source fingerprint mismatch')
            output=(directory/'point.out').read_text();outputs.append(output)
            lines=[line.strip() for line in (directory/'point.engrad').read_text().splitlines() if line.strip() and not line.startswith('#')]
            natoms=int(lines[0]);assert natoms==len(case['symbols'])
            energies.append(float(lines[1])); gradients.append(np.asarray([float(x) for x in lines[2:2+3*natoms]]).reshape(natoms,3).tolist())
            coordinates=np.asarray([[float(x) for x in line.split()] for line in lines[2+3*natoms:]])
            assert np.array_equal(coordinates[:,0],case['atomic_numbers'])
            np.testing.assert_allclose(coordinates[:,1:]*.529177210903,point['coordinates_angstrom'],atol=1e-7,rtol=0)
            fingerprint=hashlib.sha256(json.dumps(saved,sort_keys=True).encode()).hexdigest();fingerprints.append(fingerprint)
            spin=re.findall(r'Expectation value of <S\*\*2>\s*:\s*([-+\d.]+)',output)
            spin_values.append(float(spin[-1]) if spin else 0.)
        xyz=np.asarray(case['points'][0]['coordinates_angstrom'])
        block=outputs[0].rsplit('HIRSHFELD ANALYSIS',1)[1]
        hirshfeld=re.findall(r'^\s*(\d+)\s+([A-Z][a-z]?)\s+([-+\d.]+)\s+([-+\d.]+)\s*$',block,re.M)
        if [int(row[0]) for row in hirshfeld]!=list(range(len(xyz))):raise RuntimeError('incomplete independent Hirshfeld populations')
        raw=np.asarray([float(row[2]) for row in hirshfeld]);closure=(float(np.sum(raw))-case['charge'])/len(raw)
        charges=cm5_charges_from_hirshfeld(case['atomic_numbers'],xyz,raw-closure)
        orders={}
        for left,right,value in re.findall(r'B\(\s*(\d+)-\w+,\s*(\d+)-\w+\s*\)\s*:\s*([-+\d.]+)',outputs[0]):orders[(int(left),int(right))]=float(value)
        # Freeze the independent central population/topology once, before any
        # model evaluation or inspection of the control energy errors.
        model=compile_zaff_seed_model(case['symbols'],xyz,cm5_charges=charges,
            mayer_bond_orders=orders,charge_owner='USER',bond_order_owner='USER',
            charge_source='ORCA-6.1.1 Hirshfeld + resident CM5PAC-2015; uniform integrated-charge closure correction',
            bond_order_source='ORCA-6.1.1 central Mayer orders')
        if model['topology_bonds']!=[[0,1],[0,2],[0,3]]:raise RuntimeError('independent center did not produce the declared LnX3 topology')
        model['independent_reference_provenance']={'center_electronic_sha256':fingerprints[0],'method':plan['method'],
            'raw_hirshfeld_charges':raw.tolist(),'uniform_hirshfeld_charge_correction_e':-closure,
            'frozen_cm5_charges':charges.tolist(),'fixed_geometric_design':True,'fit_points':0}
        (destination/case['name']/'frozen-zaff-cm5-model.json').write_text(json.dumps(model,indent=2,sort_keys=True)+'\n')
        direction=xyz/case['radius_angstrom']
        spin=(case['multiplicity']-1)/2; ideal=spin*(spin+1)
        reference={'coordinates_angstrom':[p['coordinates_angstrom'] for p in case['points']],
            'energies_hartree':energies,'gradients_hartree_per_bohr':gradients,
            'offsets_angstrom':[p['offset_angstrom'] for p in case['points']],'direction_dxyz_bohr_dR_bohr':direction.tolist(),
            'center_index':0,'minus_step_index':1,'plus_step_index':2,
            'selection_policy':'FIXED_GEOMETRIC_DESIGN_NO_ZAFF_SELECTION','fit_points':0,
            'source_fingerprints':fingerprints,'electronic_converged':True,
            'spin_state_accepted':all(abs(s-ideal)<=.05 for s in spin_values),
            'spin_squared_expectations':spin_values,'spin_squared_ideal':ideal,'spin_squared_maximum_deviation':.05,
            'method':plan['method'],'scope':plan['scope'],'charge':case['charge'],'multiplicity':case['multiplicity']}
        (destination/case['name']/'electronic-reference.json').write_text(json.dumps(reference,indent=2,sort_keys=True)+'\n')
        try:report=qualify_lanthanide_radial_channel(model,reference)
        except ValueError as error:report={'status':'REFERENCE_OR_MODEL_REJECTED','passed':False,'reason':str(error)}
        report['case']=case['name'];reports.append(report)
        (destination/case['name']/'qualification.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
        print(case['name'],report['status'],report.get('maximum_relative_energy_error_hartree'),report.get('maximum_projected_gradient_error_hartree_per_bohr'),flush=True)
    summary={'schema':SCHEMA,'host':socket.gethostname(),'acquisition_plan_sha256':digest(destination/'acquisition-plan.json'),
        'reference_method':plan['method'],'scope':plan['scope'],'points_acquired':sum(len(c['points']) for c in plan['cases']),'new_points_selected_from_zaff':0,'fit_points':0,
        'profile':'ZAFF_CM5','optional_gfnff_eeq_hybrid_qualified':False,
        'global_lanthanide_qualification':False,'cases':reports}
    (destination/'qualification-summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    return summary

def refine(plan, destination, curvature_directory):
    import re
    import numpy as np
    from matrix_architect.lanthanide_refinement import refine_lanthanide_seed_parameters,PARAMETER_FAMILY
    from matrix_architect.lanthanide_qualification import qualify_lanthanide_radial_channel,model_fingerprint
    curvature_plan=json.loads((curvature_directory/'acquisition-plan.json').read_text())
    if not plan['refinement_reference'] or not curvature_plan['independent_curvature_controls']:raise ValueError('fixed refinement and independent curvature plans required')
    design={'schema':'matrix.zaff.lanthanide_fit_design.v1','parameter_family':list(PARAMETER_FAMILY),
        'reference_plan_sha256':digest(destination/'acquisition-plan.json'),'curvature_plan_sha256':digest(curvature_directory/'acquisition-plan.json'),
        'training_indices':plan['fixed_training_indices'],'validation_indices':[3,4,7,8,11,12,13,14],
        'independent_curvature_stencils':[[7,11,12],[8,13,14]],'maximum_function_evaluations_per_case':2500,
        'energy_tolerance_hartree':1e-4,'gradient_tolerance_hartree_per_bohr':1e-4,'curvature_tolerance_hartree_per_bohr2':1e-4,
        'candidate_selection':'ONE_PREDECLARED_PARAMETER_FAMILY_FIT_ON_TRAINING_ONLY','source_point_selection':'FIXED_GEOMETRIC_DESIGN_NO_ZAFF_SELECTION'}
    design_path=destination/'refinement-plan.json';serialized=json.dumps(design,indent=2,sort_keys=True)+'\n'
    if design_path.exists() and design_path.read_text()!=serialized:raise ValueError('immutable refinement plan changed')
    design_path.write_text(serialized)
    def run(case):
        directory=destination/case['name'];reference=json.loads((directory/'electronic-reference.json').read_text())
        prior=json.loads((directory/'frozen-zaff-cm5-model.json').read_text())
        extra=next(c for c in curvature_plan['cases'] if c['name']==case['name'])
        if extra['atomic_numbers']!=case['atomic_numbers'] or extra['multiplicity']!=case['multiplicity']:raise ValueError('curvature controls do not match the electronic state')
        # Bind independent sources before fitting, but the fitting owner only
        # consumes the declared seven training indices of the original panel.
        for point in extra['points']:
            folder=Path(point['input']).parent;saved=json.loads((folder/'completed.json').read_text())
            if not saved['completed'] or saved['input_sha256']!=digest(point['input']) or saved['output_sha256']!=digest(folder/'point.out') or saved['engrad_sha256']!=digest(folder/'point.engrad'):raise ValueError('independent curvature source fingerprint mismatch')
            raw=[x.strip() for x in (folder/'point.engrad').read_text().splitlines() if x.strip() and not x.startswith('#')]
            assert int(raw[0])==4
            reference['coordinates_angstrom'].append(point['coordinates_angstrom']);reference['offsets_angstrom'].append(point['offset_angstrom'])
            reference['energies_hartree'].append(float(raw[1]));reference['gradients_hartree_per_bohr'].append(np.asarray([float(x) for x in raw[2:14]]).reshape(4,3).tolist())
            reference['source_fingerprints'].append(hashlib.sha256(json.dumps(saved,sort_keys=True).encode()).hexdigest())
            spin=re.findall(r'Expectation value of <S\*\*2>\s*:\s*([-+\d.]+)',(folder/'point.out').read_text())
            value=float(spin[-1]) if spin else 0.
            reference['spin_state_accepted'] &= abs(value-reference['spin_squared_ideal'])<=reference['spin_squared_maximum_deviation']
        reference['curvature_validation_stencils']=design['independent_curvature_stencils']
        candidate_path=directory/'refined-zaff-cm5-model.json';fit_path=directory/'parameter-refinement.json'
        if candidate_path.exists() and fit_path.exists():
            candidate=json.loads(candidate_path.read_text());fit=json.loads(fit_path.read_text())
            if model_fingerprint(candidate)!=fit['candidate_model_sha256'] or fit['prior_model_sha256']!=model_fingerprint(prior):raise ValueError('fitted checkpoint fingerprint mismatch')
            print(case['name'],'RESUMED_FITTED_MODEL',flush=True)
        else:
            candidate,fit=refine_lanthanide_seed_parameters(prior,reference,training_indices=design['training_indices'],maximum_evaluations=design['maximum_function_evaluations_per_case'])
            candidate_path.write_text(json.dumps(candidate,indent=2,sort_keys=True)+'\n');fit_path.write_text(json.dumps(fit,indent=2,sort_keys=True)+'\n')
        report=qualify_lanthanide_radial_channel(candidate,reference,validation_indices=design['validation_indices'])
        report.update(case=case['name'],refinement_plan_sha256=digest(design_path),model_file_sha256=digest(candidate_path))
        (directory/'refined-electronic-reference.json').write_text(json.dumps(reference,indent=2,sort_keys=True)+'\n')
        (directory/'refined-qualification.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
        print(case['name'],report['status'],'E',report['maximum_relative_energy_error_hartree'],'G',report['maximum_projected_gradient_error_hartree_per_bohr'],'H',report['radial_curvature_error_hartree_per_bohr2'],flush=True)
        return report
    with ThreadPoolExecutor(max_workers=6) as pool:reports=list(pool.map(run,plan['cases']))
    summary={'schema':'matrix.zaff.refined_lanthanide_panel.v1','host':socket.gethostname(),'reference_method':plan['method'],
        'refinement_plan_sha256':digest(design_path),'qualified_cases':sum(r['passed'] for r in reports),'case_count':len(reports),
        'new_points_selected_from_zaff':0,'profile':'ZAFF_CM5','optional_gfnff_eeq_hybrid_qualified':False,
        'scope':plan['scope'],'global_lanthanide_qualification':False,'cases':reports}
    (destination/'refinement-summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    return summary

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--orca',type=Path,default=Path.home()/'orca_6_1_1/orca')
    parser.add_argument('--acquire',action='store_true')
    parser.add_argument('--analyze',action='store_true')
    parser.add_argument('--refinement-reference',action='store_true')
    parser.add_argument('--curvature-controls',action='store_true')
    parser.add_argument('--final-controls',action='store_true')
    parser.add_argument('--refine',action='store_true')
    parser.add_argument('--curvature-directory',type=Path)
    args=parser.parse_args();verified_host();args.destination=args.destination.resolve();args.destination.mkdir(parents=True,exist_ok=True)
    plan=prepare(args.destination,args.orca,refinement_reference=args.refinement_reference,curvature_controls=args.curvature_controls,final_controls=args.final_controls)
    if args.acquire and not acquire(plan,args.destination):return 1
    if args.analyze:
        if args.curvature_controls:raise ValueError('curvature controls are evaluated against the matching refinement panel')
        analyze(plan,args.destination)
    if args.refine:
        if args.curvature_directory is None:raise ValueError('independent curvature directory required')
        refine(plan,args.destination,args.curvature_directory.resolve())
    return 0
if __name__=='__main__':raise SystemExit(main())
