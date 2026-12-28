#!/usr/bin/env python3
"""Fit existing ZAFF SPF functions from fixed training data; certify new controls."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT)]+[str(p) for p in sorted((ROOT/'packages').glob('*/src'))]
from tools.validation.run_zaff_lanthanide_qualification import verified_host,digest
from matrix_architect.lanthanide_refinement import refine_lanthanide_spf_parameters
from matrix_architect.lanthanide_qualification import model_fingerprint,qualify_lanthanide_radial_channel


def fit(directory,final_directory):
    plan=json.loads((directory/'acquisition-plan.json').read_text())
    final_plan=json.loads((final_directory/'acquisition-plan.json').read_text())
    if not final_plan.get('final_independent_controls'):raise ValueError('new predeclared independent final controls required')
    design={'schema':'matrix.zaff.lanthanide_spf_fit_design.v3','source_plan_sha256':digest(directory/'acquisition-plan.json'),
        'final_control_plan_sha256':digest(final_directory/'acquisition-plan.json'),'training_indices':plan['fixed_training_indices'],
        'degrees_considered':[4,6,8],'selection':'TRAINING_ONLY_LEAVE_ONE_GEOMETRY_OUT','final_control_values_read_for_fit':0,'central_curvature_training':True,'curvature_cross_validation':True,
        'curvature_final_stencils':[[2,6,7],[3,8,9]],'finite_difference_step_angstrom':.005}
    target=directory/'spf-egk-cv3-fit-plan.json';text=json.dumps(design,indent=2,sort_keys=True)+'\n'
    if target.exists() and target.read_text()!=text:raise ValueError('immutable SPF fit plan changed')
    target.write_text(text)
    def run(case):
        folder=directory/case['name'];source=folder/'refined-zaff-cm5-model.json'
        parent=json.loads(source.read_text());reference=json.loads((folder/'refined-electronic-reference.json').read_text())
        output=folder/'spf-egk-cv3-refined-zaff-cm5-model.json';record=folder/'spf-egk-cv3-refinement.json'
        if output.exists() and record.exists():
            model=json.loads(output.read_text());report=json.loads(record.read_text())
            if model_fingerprint(model)!=report['candidate_model_sha256'] or report['parent_model_sha256']!=model_fingerprint(parent):raise ValueError('SPF checkpoint mismatch')
            print(case['name'],'RESUMED_SPF_FIT',flush=True)
        else:
            model,report=refine_lanthanide_spf_parameters(parent,reference,training_indices=design['training_indices'])
            output.write_text(json.dumps(model,indent=2,sort_keys=True)+'\n');record.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
            print(case['name'],'SPF_FITTED',report['selected_degree'],report['training_cv'],flush=True)
        return {'case':case['name'],'model_sha256':model_fingerprint(model),'selected_degree':report['selected_degree']}
    with ThreadPoolExecutor(max_workers=6) as pool:records=list(pool.map(run,plan['cases']))
    (directory/'spf-egk-cv3-fitted-status.json').write_text(json.dumps(records,indent=2,sort_keys=True)+'\n')


def qualify(directory,final_directory):
    import re
    import numpy as np
    from matrix_zaff.seed_runtime import evaluate_zaff_seed_model
    plan=json.loads((directory/'acquisition-plan.json').read_text());final_plan=json.loads((final_directory/'acquisition-plan.json').read_text())
    if not (directory/'spf-egk-cv3-fitted-status.json').exists():raise ValueError('all SPF models must be frozen before final controls are opened')
    models={};results=[]
    for case in plan['cases']:
        folder=directory/case['name'];model_path=folder/'spf-egk-cv3-refined-zaff-cm5-model.json'
        model=json.loads(model_path.read_text());fit=json.loads((folder/'spf-egk-cv3-refinement.json').read_text())
        if model_fingerprint(model)!=fit['candidate_model_sha256']:raise ValueError('frozen SPF model fingerprint mismatch')
        reference=json.loads((folder/'refined-electronic-reference.json').read_text())
        extra=next(c for c in final_plan['cases'] if c['name']==case['name'])
        if extra['atomic_numbers']!=case['atomic_numbers'] or extra['multiplicity']!=case['multiplicity']:raise ValueError('final controls use a different electronic state')
        first=len(reference['coordinates_angstrom'])
        for point in extra['points']:
            path=Path(point['input']).parent;saved=json.loads((path/'completed.json').read_text())
            if not saved['completed'] or saved['input_sha256']!=digest(point['input']) or saved['output_sha256']!=digest(path/'point.out') or saved['engrad_sha256']!=digest(path/'point.engrad'):raise ValueError('final electronic source checkpoint mismatch')
            raw=[x.strip() for x in (path/'point.engrad').read_text().splitlines() if x.strip() and not x.startswith('#')]
            if int(raw[0])!=4:raise ValueError('final control atom count mismatch')
            gradient=np.asarray([float(x) for x in raw[2:14]]).reshape(4,3)
            nuclei=np.asarray([[float(x) for x in line.split()] for line in raw[14:]])
            np.testing.assert_array_equal(nuclei[:,0],case['atomic_numbers'])
            np.testing.assert_allclose(nuclei[:,1:]*.529177210903,point['coordinates_angstrom'],atol=1e-7,rtol=0)
            reference['coordinates_angstrom'].append(point['coordinates_angstrom']);reference['offsets_angstrom'].append(point['offset_angstrom'])
            reference['energies_hartree'].append(float(raw[1]));reference['gradients_hartree_per_bohr'].append(gradient.tolist())
            reference['source_fingerprints'].append(hashlib.sha256(json.dumps(saved,sort_keys=True).encode()).hexdigest())
            spin=re.findall(r'Expectation value of <S\*\*2>\s*:\s*([-+\d.]+)',(path/'point.out').read_text())
            spin=float(spin[-1]) if spin else 0.
            reference['spin_state_accepted'] &= abs(spin-reference['spin_squared_ideal'])<=reference['spin_squared_maximum_deviation']
        reference['curvature_validation_stencils']=[[first+2,first+6,first+7],[first+3,first+8,first+9]]
        held=list(range(first,first+len(extra['points'])))
        report=qualify_lanthanide_radial_channel(model,reference,validation_indices=held)
        center=np.asarray(reference['coordinates_angstrom'][0]);direction=np.asarray(reference['direction_dxyz_bohr_dR_bohr'])
        radius=case['radius_angstrom'];interval=[radius-.105,radius+.105]
        # Model-only shape audit; no additional electronic points are selected.
        curvature=[]
        for offset in np.linspace(-.105,.105,65):
            value=evaluate_zaff_seed_model(model,center+offset*direction,hessian=True)
            curvature.append(float(direction.ravel()@value.hessian_hartree_per_bohr2@direction.ravel()))
        report['checks']['finite_domain_positive_radial_curvature']=bool(np.all(np.isfinite(curvature)) and min(curvature)>0.)
        report['passed']=bool(all(report['checks'].values()))
        report['status']='QUALIFIED_FOR_DECLARED_RADIAL_CHANNEL' if report['passed'] else 'FAILED_INDEPENDENT_ELECTRONIC_CONTROLS'
        report.update(case=case['name'],qualified_radius_interval_angstrom=interval,reference_radius_angstrom=radius,
            shape_audit_grid_count=65,minimum_shape_audit_radial_curvature_hartree_per_bohr2=min(curvature),
            spf_fit_plan_sha256=digest(directory/'spf-egk-cv3-fit-plan.json'),final_control_plan_sha256=digest(final_directory/'acquisition-plan.json'))
        (folder/'spf-egk-cv3-final-reference.json').write_text(json.dumps(reference,indent=2,sort_keys=True)+'\n')
        (folder/'spf-egk-cv3-final-qualification.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
        models[case['name']]={'model':model,'reference':reference,'qualification':report}
        results.append(report)
        print(case['name'],report['status'],'E',report['maximum_relative_energy_error_hartree'],'G',report['maximum_projected_gradient_error_hartree_per_bohr'],'H',report['radial_curvature_error_hartree_per_bohr2'],flush=True)
    summary={'schema':'matrix.zaff.qualified_lanthanide_radial_library.v1','reference_method':plan['method'],
        'global_elemental_or_angular_qualification':False,'optional_GFNFF_EEQ_hybrid_qualified':False,
        'qualified_count':sum(r['passed'] for r in results),'case_count':len(results),
        'qualification_scope':'Frozen CM5 LnX3 artifacts in a finite symmetric radial channel; no elemental, angular, excited-state or solvent transfer',
        'cases':models}
    (directory/'spf-egk-cv3-final-library.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    return summary

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);parser.add_argument('final_directory',type=Path)
    parser.add_argument('--qualify',action='store_true')
    args=parser.parse_args();verified_host()
    if args.qualify:qualify(args.directory.resolve(),args.final_directory.resolve())
    else:fit(args.directory.resolve(),args.final_directory.resolve())
if __name__=='__main__':main()
