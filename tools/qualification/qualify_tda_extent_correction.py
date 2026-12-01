#!/usr/bin/env python3
"""One-parameter minimax extent correction using existing Oracle references."""
from dataclasses import replace
from pathlib import Path
import hashlib,json,platform
import qualify_tda_jk_references as r
from matrix_gfn2 import (ImportedTDAResult, TDAExtentCorrectionParameters,
    imported_orbital_extents, imported_tda_extents, correct_imported_tda_extent_energies,
    ProjectedTDAVirtualSpace)
from matrix_gfn2.tda_virtual_space import _reference_fingerprint
from scipy.optimize import linprog

q,np=r.q,r.np
OUT=q.ROOT/'docs/reports/tda_extent_correction_20261022'
AROM=Path('/example/compute-workspace/MATRIX-runs/tda-pyridine-pyrrole-20261022-v1/docs/reports/tda_pyridine_pyrrole_20261022')
BASES=Path('/example/compute-workspace/MATRIX-runs/tda-frozen-validation-20261022-v1/docs/reports/tda_frozen_validation_20261022')
URACIL=Path('/example/compute-workspace/MATRIX-runs/tda-uracil-application-20261022-v1/docs/reports/tda_uracil_application_20261022/results/pbe0_avtz')


def minimax(rows):
    e=np.array([x['error_ev'] for x in rows]);f=np.array([x['feature_ev'] for x in rows])
    opt=linprog([0.,1.],A_ub=np.vstack([np.c_[f,-np.ones(len(f))],np.c_[-f,-np.ones(len(f))]]),
                b_ub=np.r_[-e,e],bounds=[(0,None),(0,None)],method='highs')
    if not opt.success:raise RuntimeError(opt.message)
    return float(opt.x[0]),float(opt.x[1])


def metrics(rows,coefficient=None,key='corrected_error_ev'):
    e=[x['error_ev'] if coefficient is None and key=='error_ev' else
       x['error_ev']+coefficient*x['feature_ev'] if coefficient is not None else x[key] for x in rows]
    if not e:return dict(states=0,mae_ev=None,max_abs_error_ev=None)
    worst=max(zip(rows,e),key=lambda pair:abs(pair[1]))
    return dict(states=len(e),mae_ev=float(np.mean(np.abs(e))),max_abs_error_ev=float(max(map(abs,e))),
        worst_state=dict(system=worst[0]['system'],target=worst[0]['target'],error_ev=worst[1]))


def load(system):
    folder=URACIL if system=='uracil' else (AROM if system in ('pyridine','pyrrole') else BASES)/system/'results/pbe0_avtz'
    old=json.loads((folder/'result.json').read_text());ref=q.ImportedTDAReference.from_npz(folder/'reference.npz')
    mol=q.gto.M(atom=[(int(z),xyz) for z,xyz in zip(ref.atomic_numbers,ref.coordinates_bohr)],basis=old['basis'],cart=True,unit='Bohr',verbose=0)
    ref=replace(ref,radial_second_moment_ao=mol.intor('int1e_r2'))
    spectrum=np.load(folder/'selected_full.npz');no=int(sum(ref.occupations>1));vi=np.flatnonzero(ref.occupations<1)
    result=ImportedTDAResult(ref.model_id,q.OhnoTDAParameters(old['response_exchange'],extent_exchange_damping=0),
        q.ImportedTDASelection(old['full_window_ev']),spectrum['energies_hartree'],spectrum['amplitudes'],
        np.repeat(np.flatnonzero(ref.occupations>1),len(vi)),np.tile(vi,no),vi,0,
        np.array(old['selected']['residuals_hartree']),True,'archived-scipy-arpack',None,spectrum['oscillator_strengths'])
    return old,ref,result


def invariance(ref,result,diag):
    offset=np.array([1.3,-2.1,.7]);mu=ref.dipole_ao;second=ref.radial_second_moment_ao
    shifted=replace(ref,coordinates_bohr=ref.coordinates_bohr-offset,
        dipole_ao=mu+offset[:,None,None]*ref.overlap,
        radial_second_moment_ao=second+2*np.einsum('d,dmn->mn',offset,mu)+(offset@offset)*ref.overlap)
    translated=imported_tda_extents(shifted,result)
    rotation=np.linalg.qr(np.random.default_rng(17).normal(size=(3,3)))[0]
    rotated=replace(ref,coordinates_bohr=ref.coordinates_bohr@rotation.T,
                    dipole_ao=np.einsum('de,emn->dmn',rotation,mu))
    rd=imported_tda_extents(rotated,result)
    signs=np.where(np.arange(ref.coefficients.shape[1])%2,-1.,1.)
    phase_ref=replace(ref,coefficients=ref.coefficients*signs)
    phase_result=replace(result,amplitudes=result.amplitudes*signs[result.occupied_orbitals]*signs[result.virtual_orbitals])
    pd=imported_tda_extents(phase_ref,phase_result)
    vi=result.retained_virtual_orbitals;no=int(sum(ref.occupations>1));nv=len(vi)
    vr=np.linalg.qr(np.random.default_rng(43).normal(size=(nv,nv)))[0]
    space=ProjectedTDAVirtualSpace(_reference_fingerprint(ref),vi,vr,
        vr.T@(ref.orbital_energies_hartree[vi,None]*vr),np.ones(nv),nv,nv,np.array([],dtype=int),None)
    projected=replace(result,selection=None,virtual_space=space,retained_virtual_orbitals=np.arange(nv),
        virtual_orbitals=np.tile(np.arange(nv),no),amplitudes=(result.amplitudes.reshape(-1,no,nv)@vr).reshape(result.amplitudes.shape))
    vd=imported_tda_extents(ref,projected)
    errors={}
    for label,d in [('translation',translated),('rotation',rd),('MO_phase',pd),('virtual_rotation',vd)]:
        errors[label+'_max_radius_error_bohr']=float(max(np.max(np.abs(d.hole_radii_bohr-diag.hole_radii_bohr)),np.max(np.abs(d.particle_radii_bohr-diag.particle_radii_bohr))))
    errors['translation_centroid_error_bohr']=float(np.max(np.abs(translated.particle_centroids_bohr-(diag.particle_centroids_bohr-offset))))
    if max(errors.values())>1e-7:raise RuntimeError(f'Extent invariance failed: {errors}')
    return errors


def main():
    if not platform.node().startswith('oracle'):raise SystemExit('Run numerical qualification on Oracle')
    q.lib.num_threads(8);protocol=json.loads((OUT/'protocol.json').read_text());systems=protocol['training_molecules']+protocol['control_molecules']
    rows=[];checks={};cached={}
    for system in systems:
        old,ref,result=load(system);diag=imported_tda_extents(ref,result);orb=imported_orbital_extents(ref)
        matched=max(max(abs(diag.hole_radii_bohr[i]**2-d['hole_variance_bohr2']),abs(diag.particle_radii_bohr[i]**2-d['particle_variance_bohr2'])) for i,d in enumerate(old['descriptors']))
        if matched>1e-7:raise RuntimeError('New density moments disagree with archived descriptors')
        cached[system]=(old,ref,result);checks[system]=dict(archived_variance_max_difference_bohr2=float(matched),orbital_count=len(orb.radii_bohr))
        if system=='imidazole':checks[system].update(invariance(ref,result,diag))
        for target in old['assignments']:
            row=dict(system=system,target=target['metadata_index'],family=target['family'],resolved=target['resolved'],tbe_ev=target['tbe_ev'])
            if target['resolved']:
                k=target['reference_root']-1
                row.update(root=k+1,energy_ev=float(result.excitation_energies_hartree[k]*q.EV),
                    error_ev=float(result.excitation_energies_hartree[k]*q.EV-target['tbe_ev']),
                    sigma_h_bohr=float(diag.hole_radii_bohr[k]),sigma_p_bohr=float(diag.particle_radii_bohr[k]),
                    radius_ratio=float(diag.particle_to_hole_radius_ratio[k]),
                    feature_ev=float(q.EV*result.parameters.exact_exchange*diag.inverse_radius_excess_bohr_inverse[k]) if target['family']=='rydberg' else 0.)
            rows.append(row)
    sample=[x for x in rows if x['resolved'] and x['family']=='rydberg']
    training=[x for x in sample if x['system'] in protocol['training_molecules']]
    controls=[x for x in sample if x['system'] in protocol['control_molecules']]
    c,objective=minimax(training);folds=[]
    for system in systems:
        tr=[x for x in sample if x['system']!=system];held=[x for x in sample if x['system']==system]
        cv,_=minimax(tr)
        for row in held:row['lomo_scale']=cv;row['lomo_error_ev']=row['error_ev']+cv*row['feature_ev']
        folds.append(dict(held_molecule=system,scale=cv,held_metrics=metrics(held,cv)))
    for system,(old,ref,result) in cached.items():
        indices=[x['root']-1 for x in sample if x['system']==system]
        before_amplitudes=result.amplitudes.copy();before_f=result.oscillator_strengths.copy()
        correction=correct_imported_tda_extent_energies(ref,result,parameters=TDAExtentCorrectionParameters(c),state_indices=indices)
        unselected=np.ones(len(result.amplitudes),bool);unselected[indices]=False
        if not np.array_equal(correction.corrected_excitation_energies_hartree[unselected],result.excitation_energies_hartree[unselected]):raise RuntimeError('Unselected energies changed')
        if not np.array_equal(result.amplitudes,before_amplitudes) or not np.array_equal(result.oscillator_strengths,before_f):raise RuntimeError('Input response mutated')
        for row in rows:
            if row['system']==system and row['resolved']:
                k=row['root']-1;row['shift_ev']=float(correction.corrections_ev[k]);row['corrected_error_ev']=float(correction.corrected_excitation_energies_hartree[k]*q.EV-row['tbe_ev'])
        empty=correct_imported_tda_extent_energies(ref,result,parameters=TDAExtentCorrectionParameters(c),state_indices=[])
        if not np.array_equal(empty.corrected_excitation_energies_hartree,result.excitation_energies_hartree):raise RuntimeError('Empty selection changed energies')
        checks[system]['unselected_energies_and_input_response_unchanged']=True
    payload=dict(protocol=protocol,calibrated_scale=c,training_objective_ev=objective,
        metrics={label:dict(baseline=metrics(v,key='error_ev'),corrected=metrics(v,c)) for label,v in [('training',training),('controls',controls),('all_rydberg',sample)]},
        by_molecule={s:dict(baseline=metrics([x for x in sample if x['system']==s],key='error_ev'),corrected=metrics([x for x in sample if x['system']==s],c)) for s in systems},
        leave_molecule_out=dict(folds=folds,baseline=metrics(sample,key='error_ev'),predicted=metrics(sample,key='lomo_error_ev')),
        numerical_checks=checks,rows=rows,complete=True,
        note='One explicit empirical coefficient, fitted only on three inspected aromatics to minimax error. Controls were inspected previously but are excluded from coefficient fitting. Cross-validation is by whole molecule; it is not a blind validation. No production default parameter, eigenvector, intensity, ordering, gradient or Hessian changed.',
        host=platform.node(),source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),q.ROOT/'packages/matrix-gfn2/src/matrix_gfn2/tda_extent_correction.py',q.ROOT/'packages/matrix-gfn2/src/matrix_gfn2/imported_tda.py']})
    q.write_json(OUT/'summary.json',payload)
    print(json.dumps({k:payload[k] for k in ('calibrated_scale','metrics','by_molecule','leave_molecule_out')},indent=2))

if __name__=='__main__':main()
