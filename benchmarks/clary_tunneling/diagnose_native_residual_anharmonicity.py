"""Complete-rate component controls for the qualified invariant scalar.

Reference replacements are diagnostic only, never inputs to a fitted model.
Every rate retains the shared WL/tail/LAM/rotation/reactant statistical owner.
"""
import json,socket
from dataclasses import replace
import numpy as np
from scipy.optimize import linear_sum_assignment
from compute_reference_lam_rates import ROOT,DEST,input_data,source_path,serial
from freeze_reference_sctst_sct import compute_spectra,complete_statistics


def aligned_rows(folder):
    manifest=json.loads((folder/'fields.json').read_text())
    rows=sorted([dict(np.load(ROOT/r['file'])) for r in manifest['nodes']],key=lambda r:float(r['arc']))
    center=next(r for r in rows if float(r['arc'])==0.)
    # The exact TS-outward frame tracking used by source_path. Occupations
    # must follow these columns when splitting harmonic and anharmonic energy.
    for sign in (-1,1):
        last=center['vectors']
        for r in sorted([r for r in rows if sign*float(r['arc'])>0],key=lambda r:abs(float(r['arc']))):
            order=linear_sum_assignment(-abs(last.T@r['vectors']))[1]
            r['frequencies_cm']=r['frequencies_cm'][order];r['vectors']=r['vectors'][:,order];last=r['vectors']
    return rows


def run(case):
    fitted=ROOT/'docs/reports/native_rigid_invariance_20261026'/case
    folder=ROOT/'docs/reports/native_residual_anharmonicity_20261026'/case;folder.mkdir(parents=True,exist_ok=True)
    d=input_data(case)
    lam0=d['extra_spectral_sectors'][0]['ground_included_in_source_cm'] if d['extra_spectral_sectors'] else 0.
    d['A']=d['A']+lam0;d['model']=replace(d['model'],zero_point_cm=d['model'].zero_point_cm+lam0)
    path0=d['path'];v0=d['values'].copy()
    path1,v1,_=source_path(case,d['states'],fields_directory=fitted/'path_fields')
    r0=aligned_rows(DEST/case/'owner_aligned_fields');r1=aligned_rows(fitted/'path_fields')
    arcs=np.array([float(r['arc']) for r in r0])
    if not np.array_equal(arcs,[float(r['arc']) for r in r1]):raise ValueError('common source support required')
    dw=np.array([m['frequencies_cm']-r['frequencies_cm'] for r,m in zip(r0,r1)])
    electronic=np.array([m['electronic_cm']-r['electronic_cm'] for r,m in zip(r0,r1)])[:,None]
    vacuum=(v1[:,[0]]-v0[:,[0]])-electronic
    harmonic_vacuum=.5*dw.sum(axis=1)[:,None]
    harmonic_excitation=dw@d['states'].T
    excitation=(v1-v1[:,[0]])-(v0-v0[:,[0]])
    parts=dict(electronic=electronic,harmonic_vacuum=harmonic_vacuum,
        anharmonic_vacuum=vacuum-harmonic_vacuum,harmonic_excitation=harmonic_excitation,
        anharmonic_excitation=excitation-harmonic_excitation)
    if not np.allclose(sum(parts.values()),v1-v0,rtol=0,atol=1e-8):raise ValueError('energy decomposition failed')
    variants={label:(path0,v0+delta) for label,delta in parts.items()}
    variants['mass_only']=(path1,v0);variants['full_fit']=(path1,v1)
    variants['fit_with_reference_harmonic_energies']=(path1,v1-harmonic_vacuum-harmonic_excitation)
    cached=json.loads((fitted/'complete_rate_comparison.json').read_text());reference=np.array(cached['rates']['original_PES'])
    report=dict(case=case,temperatures_K=d['T'],units=d['units'],rates={},relative_errors={},
        diagnostic_only=True,fit_uses_no_reference_replacements=True,new_source_observations=0,
        identical_WL_DVR_rotations_and_TS_core=True,component_percentages_are_not_additive=True,
        path_energy_components=[dict(arc=float(s),electronic_cm=float(parts['electronic'][i,0]),
            harmonic_vacuum_cm=float(harmonic_vacuum[i,0]),anharmonic_vacuum_cm=float(parts['anharmonic_vacuum'][i,0]),
            maximum_harmonic_excitation_error_cm=float(np.max(abs(harmonic_excitation[i]))),
            maximum_anharmonic_excitation_error_cm=float(np.max(abs(parts['anharmonic_excitation'][i])))) for i,s in enumerate(arcs)])
    for label,(path,values) in variants.items():
        target=folder/(label+'.json')
        if target.exists():result=json.loads(target.read_text())
        elif label=='full_fit':result=json.loads((fitted/'native_partition_complete_rates.json').read_text())
        else:
            d['path']=path;d['values']=values;d['output_directory']=folder/label
            e,table,_=compute_spectra(d,only_hybrid=True)
            result=complete_statistics(d,e,table,save_spectra=False)
            target.write_text(json.dumps(serial(result),indent=2)+'\n')
        rates=np.asarray(result['rates'])[0];report['rates'][label]=rates;report['relative_errors'][label]=rates/reference-1
        (folder/'diagnosis.json').write_text(json.dumps(serial(report),indent=2)+'\n')
        print('RESIDUAL_COMPONENT',case,label,report['relative_errors'][label],flush=True)


if __name__=='__main__':
    if socket.gethostname() not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):
        raise RuntimeError('verified compute host required')
    import sys
    for case in sys.argv[1:] or ['OH_CH4','H_NH3']:run(case)
