"""Matched full-statistics rate test of the fixed-budget native scalar fit.

Only the fitted potential is evaluated off its anchors. Original-PES derivative
and statistical checkpoints are read unchanged. No source points are acquired.
"""
import json,time,socket,hashlib
import numpy as np
from fit_oh_ch4_local_native_partition import (
    ROOT,BASE,SOURCE,FOLDER,CASE,MASS,KANG,CM_PER_HARTREE,BOHR_TO_ANGSTROM,
    prepare,chart_map,read_gic_definition_from_xyzin,bond_change_analysis_definition,
    _symmetry_operations,read_sectioned_lines,EH_KCAL)
from matrix_gf import acquire_tiered_anharmonic
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field
from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
from matrix_trinity.sonic_thermochemistry import solve_sonic_hdcpt2


def potential_identity():
    paths=[ROOT/'benchmarks/clary_tunneling/fit_oh_ch4_local_native_partition.py',
        ROOT/'packages/matrix-architect/src/matrix_architect/internal_path_progress.py',
        ROOT/'packages/matrix-architect/src/matrix_architect/native_exchange_partition.py',
        ROOT/'packages/matrix-architect/src/matrix_architect/native_local_field.py',
        ROOT/'packages/matrix-smith/src/matrix_smith/native_displacement.py']
    return hashlib.sha256(b''.join(p.read_bytes() for p in paths+globals().get('identity_extra_files',[]))).hexdigest()


def acquire_fields(potential,raw,*,active_mode_indices=None,atom_symbols=None):
    folder=FOLDER/'path_fields';identity=potential_identity()
    manifest_path=folder/'fields.json'
    if manifest_path.exists():
        previous=json.loads(manifest_path.read_text()).get('potential_source_sha256','unversioned')
        if previous!=identity:
            archive=FOLDER/('path_fields_'+previous[:12])
            if archive.exists():raise ValueError('field checkpoint archive already exists')
            folder.rename(archive)
    folder.mkdir(parents=True,exist_ok=True)
    original=BASE/CASE/'owner_aligned_fields'
    manifest=json.loads((original/'fields.json').read_text())
    data=json.loads((SOURCE/CASE/'path.json').read_text())
    points={float(r['arc_A_sqrt_amu']):r for r in data['points']+data['rejected_fields']}
    ref=json.loads((SOURCE/CASE/'references.json').read_text())['reactant_energy_kcal']/EH_KCAL
    definition_path=SOURCE/CASE/'TS.xyzin'
    definition=bond_change_analysis_definition(read_gic_definition_from_xyzin(definition_path),
        atom_symbols=atom_symbols if atom_symbols is not None else __import__('qualify_alternative_reactions').SPECS[CASE]['atoms'],
        symmetry_operations=_symmetry_operations(read_sectioned_lines(definition_path)))
    report=dict(nodes=[],failed=[],potential_source_sha256=identity,source_extra_Hessians=0,source_extra_IRC_points=0,
        fitted_potential_only=True,TS_fourjet_preserved=True,
        geometry_metric='identical frozen source G/G1/G2 and Podolsky scalar',
        original_source_nodes=len(manifest['nodes']))
    def save():(folder/'fields.json').write_text(json.dumps(report,indent=2)+'\n')
    for item in sorted(manifest['nodes'],key=lambda r:abs(r['arc_A_sqrt_amu'])):
        arc=float(item['arc_A_sqrt_amu']);target=folder/f'node_{arc:+.9f}.npz'
        started=time.perf_counter()
        try:
            if not target.exists():
                original_packet=dict(np.load(ROOT/item['file']))
                if arc==0.:
                    # The partition protects the complete local TS four-jet.
                    # Identical coordinates and metric imply identical TS input.
                    np.savez_compressed(target,**original_packet)
                else:
                    row=points[arc];exclude=[0] if CASE=='OH_CH4' else []
                    active=(np.delete(np.arange(len(row['frequencies_cm'])),exclude) if active_mode_indices is None
                            else np.asarray(active_mode_indices(arc,row),int))
                    w=np.asarray(row['frequencies_cm'])[active]
                    v=np.asarray(row['vectors'])[:,active];xyz=original_packet['xyz']
                    l=v/np.repeat(np.sqrt(MASS),3)[:,None]*np.sqrt(KANG/w)[None,:]
                    geometry=chart_map(definition,xyz,MASS,l,FOLDER/f'rate_geometry_{arc:+.2f}')
                    packets={}
                    def packet(q):
                        key=tuple(q)
                        if key not in packets:
                            x,a,b=geometry(q);p=potential(x)
                            g=p.gradient_hartree_per_bohr/BOHR_TO_ANGSTROM
                            h=a.T@p.hessian_hartree_per_bohr2@a/BOHR_TO_ANGSTROM**2+np.einsum('i,iab->ab',g,b)
                            packets[key]=(p.energy_hartree*CM_PER_HARTREE,a.T@g*CM_PER_HARTREE,(h+h.T)/2*CM_PER_HARTREE)
                        return packets[key]
                    scans=[acquire_tiered_anharmonic(lambda q:packet(q)[0],lambda q:packet(q)[1],
                        lambda q:packet(q)[2],np.zeros(len(w)),reaction_mode=0,
                        primary_modes=range(1,len(w)),steps=step) for step in (.04,.06)]
                    c,q=[np.nan_to_num((.06**2*scans[0][k]-.04**2*scans[1][k])/(.06**2-.04**2))
                         for k in ('cubic','quartic')]
                    field=SonicVPT2Input(scans[0]['reference_hessian']/CM_PER_HARTREE,c/CM_PER_HARTREE,q/CM_PER_HARTREE,
                        original_packet['G'],original_packet['G1'],original_packet['G2'],original_packet['scalar'],'semidiagonal_model')
                    np.savez_compressed(folder/f'raw_{arc:+.9f}.npz',hessian=field.harmonic_sonic,
                        cubic=field.cubic_sonic,quartic=field.quartic_sonic,G=field.metric_sonic,
                        G1=field.metric_first_sonic,G2=field.metric_second_sonic,scalar=field.pseudopotential_cm)
                    ground=anharmonic_zero_point_energy(field)
                    hdc=solve_sonic_hdcpt2(field,temperatures_K=(300.,1000.),partition_model='oscillator')
                    _,m,*_=_modalize_sonic_field(field)
                    vectors=np.repeat(np.sqrt(MASS),3)[:,None]*(l@m)
                    vectors/=np.linalg.norm(vectors,axis=0)
                    np.savez_compressed(target,arc=arc,xyz=xyz,
                        electronic_cm=packet(np.zeros(len(w)))[0]-ref*CM_PER_HARTREE,
                        zero_point_cm=ground['zero_point_cm'],frequencies_cm=hdc.harmonic_frequencies_cm,
                        fundamentals_cm=hdc.fundamentals_cm,x_matrix_cm=hdc.x_matrix_cm,
                        vectors=vectors,tangent=original_packet['tangent'],hessian=field.harmonic_sonic,
                        cubic=c/CM_PER_HARTREE,quartic=q/CM_PER_HARTREE,
                        G=field.metric_sonic,G1=field.metric_first_sonic,G2=field.metric_second_sonic,scalar=field.pseudopotential_cm)
            report['nodes'].append(dict(arc_A_sqrt_amu=arc,file=str(target.relative_to(ROOT))))
            print('NATIVE_RATE_FIELD',arc,'seconds',time.perf_counter()-started,flush=True)
        except (ValueError,np.linalg.LinAlgError,FloatingPointError) as error:
            report['failed'].append(dict(arc_A_sqrt_amu=arc,reason=str(error)))
            print('NATIVE_RATE_FIELD_FAILED',arc,str(error),flush=True)
        save()
    return report


def rates():
    from compute_reference_lam_rates import input_data,source_path,serial
    from freeze_reference_sctst_sct import compute_spectra,complete_statistics
    from dataclasses import replace
    d=input_data(CASE)
    lam0=d['extra_spectral_sectors'][0]['ground_included_in_source_cm'] if d['extra_spectral_sectors'] else 0.
    d['A']=d['A']+lam0;d['model']=replace(d['model'],zero_point_cm=d['model'].zero_point_cm+lam0)
    output=dict(temperatures_K=d['T'],units=d['units'],rates={},relative_errors={},
        criterion_fraction=.30,identical_WL_DVR_rotation_and_TS_core=True,
        reference='same complete SCTST+SCT on original analytic PES; not experiment')
    for label in ('original_PES','native_partition'):
        cache=FOLDER/f'{label}_complete_rates.json'
        result=json.loads(cache.read_text()) if cache.exists() else None
        if label=='native_partition' and result is not None and result.get('potential_source_sha256')!=potential_identity():result=None
        if result is None:
            if label=='native_partition':
                d['path'],d['values'],d['source_summary']=source_path(CASE,d['states'],fields_directory=FOLDER/'path_fields')
            d['output_directory']=FOLDER/label
            e,table,diagnostics=compute_spectra(d,only_hybrid=True)
            result=complete_statistics(d,e,table)
            if label=='native_partition':result['potential_source_sha256']=potential_identity()
            cache.write_text(json.dumps(serial(result),indent=2)+'\n')
        output['rates'][label]=np.asarray(result['rates'])[0]
    error=output['rates']['native_partition']/output['rates']['original_PES']-1
    output['relative_errors']=error;output['qualified_30_percent']=bool(np.all(abs(error)<=.30))
    (FOLDER/'complete_rate_comparison.json').write_text(json.dumps(serial(output),indent=2)+'\n')
    print('COMPLETE_NATIVE_RATE_COMPARISON',serial(output),flush=True)


if __name__=='__main__':
    if socket.gethostname() not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):
        raise RuntimeError('verified compute host required')
    model,raw=prepare();report=acquire_fields(model,raw)
    if report['failed']:raise RuntimeError('complete source support not qualified; no dropped path nodes')
    rates()
