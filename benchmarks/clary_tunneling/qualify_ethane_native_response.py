"""Transfer the unchanged five-Hessian native response to the archived ethane PES.

Reuses the existing finite path, SAM fields, DVR spectra and statistical owners.
All numerical work is restricted to the named, verified compute host.
"""
import json,pickle,socket,shutil
from dataclasses import replace
from pathlib import Path
import numpy as np
import prepare_ethane_native_transfer as prep
import qualify_native_transverse_response as response
import qualify_oh_ch4_local_native_rates as acquisition
import complete_h_c2h6_kinetics as original
from compute_reference_lam_rates import source_path,occupation_domain,frozen_measure,serial
from produce_complete_h2co_constants import production_model
from freeze_reference_sctst_sct import compute_spectra,complete_statistics

ROOT=prep.ROOT;CASE=prep.CASE;DATA=prep.DATA


def normalize_source(folder):
    """Adapt archived units and fields without evaluating the source potential."""
    d,rows,summary,files,domain=original.inputs()
    support=summary['native_support_A_sqrt_amu']
    rows=[r for r in rows if support[0]<=r['arc']<=support[1]]
    base=folder/'source_adapter';out=base/CASE/'owner_aligned_fields';out.mkdir(parents=True,exist_ok=True)
    manifest=dict(nodes=[],failed=[])
    for r in rows:
        p=dict(r)
        for k in ('hessian','cubic','quartic'):p[k]=p[k]/prep.common.CM_PER_HARTREE
        target=out/f"node_{float(r['arc']):+.9f}.npz";np.savez_compressed(target,**p)
        manifest['nodes'].append(dict(arc_A_sqrt_amu=float(r['arc']),file=str(target.relative_to(ROOT))))
    (out/'fields.json').write_text(json.dumps(manifest,indent=2)+'\n')
    path=json.loads((DATA/'path_chemical.json').read_text())
    (base/CASE/'path.json').write_text(json.dumps(dict(points=path['points'],rejected_fields=path['unqualified_outer_fields'])))
    e0=next(r['electronic_cm'] for r in rows if r['arc']==0.)
    # The absolute reactant energy is the source scalar's common energy origin.
    packet=np.load(prep.FOLDER/'cartesian_anchor_+0.00.npz')
    reactant=float(packet['energy'])-e0/prep.common.CM_PER_HARTREE
    (base/CASE/'references.json').write_text(json.dumps(dict(reactant_energy_kcal=reactant*prep.EH_KCAL)))
    shutil.copy2(DATA/'TS.xyzin',base/CASE/'TS.xyzin')
    return base,d,summary


def cached_rates(path,*,expected_source_identity=None):
    if not path.exists():return None
    result=json.loads(path.read_text())
    if expected_source_identity is not None and result.get('potential_source_sha256')!=expected_source_identity:
        return None
    return result


def run():
    if socket.gethostname()!='Mac.homenet.telecomitalia.it':raise RuntimeError('verified compute host required')
    fitted,base_model,raw,owner,folder,source=response.build(CASE,prepared=prep.acquire())
    adapter,d,summary=normalize_source(folder)
    acquisition.CASE=CASE;acquisition.MASS=prep.MASS;acquisition.FOLDER=folder
    acquisition.BASE=adapter;acquisition.SOURCE=adapter
    acquisition.identity_extra_files=[Path(__file__),Path(prep.__file__),Path(response.__file__),
        ROOT/'packages/matrix-architect/src/matrix_architect/reaction_path_hessian_fit.py',
        ROOT/'packages/matrix-architect/src/matrix_architect/irc_hessian_refinement.py']
    indices={float(np.load(DATA/'SAM_path_fields'/r['archive'])['arc']):
        np.load(DATA/'SAM_path_fields'/r['archive'])['active_modes']-1
        for r in json.loads((DATA/'SAM_path_fields.json').read_text())['records']}
    report=acquisition.acquire_fields(fitted,raw,active_mode_indices=lambda arc,row:indices[arc],atom_symbols=prep.ATOMS)
    if report['failed']:raise RuntimeError('candidate lost original kinetic support; no nodes may be discarded')
    nf=pickle.loads((DATA/'TS_full_reference_normal_form.pickle').read_bytes())
    (shell,states,A,B,C),domain=occupation_domain(nf,4)
    model=production_model(nf,0.)
    weights,wl=frozen_measure(model,states,shell,folder)
    path,values,_,psummary,_=original.path_inputs(states)
    d.update(nf=nf,model=model,maximum=shell,states=states,A=A,B=B,C=C,
        keep=np.ones(len(states),bool),weights=weights,WL=wl,path=path,values=values,
        wagner=np.zeros((len(states),len(d['energies']))))
    results={}
    for label in ('original_PES','native_partition'):
        target=folder/f'{label}_complete_rates.json'
        result=cached_rates(target,expected_source_identity=report['potential_source_sha256'] if label=='native_partition' else None)
        if result is None:
            if label=='native_partition':
                p,v,s=source_path(CASE,states,fields_directory=folder/'path_fields')
                lam0=d['extra_spectral_sectors'][0]['ground_included_in_source_cm']
                d['path']=replace(p,adiabatic_potential_cm=p.adiabatic_potential_cm+lam0)
                d['values']=v+lam0
            d['output_directory']=folder/label
            e,table,diagnostics=compute_spectra(d,only_hybrid=True)
            result=serial(complete_statistics(d,e,table))
            result['potential_source_sha256']=acquisition.potential_identity()
            target.write_text(json.dumps(result,indent=2)+'\n')
        results[label]=np.asarray(result['rates'])[0]
    error=results['native_partition']/results['original_PES']-1
    output=dict(temperatures_K=d['T'],units=d['units'],rates=results,relative_errors=error,
        qualified_30_percent=bool(np.all(abs(error)<=.30)),criterion_fraction=.30,
        reference='same complete SCTST+SCT, full acquired TS field on original analytical PES; not experiment',
        identical_WL_DVR_rotation_and_TS_core=True,source_summary=summary,occupation_domain=domain,
        explicit_states=len(states),new_DVR_or_IRC_points=0)
    (folder/'complete_rate_comparison.json').write_text(json.dumps(serial(output),indent=2)+'\n')
    print('ETHANE_COMPLETE_NATIVE_RATE_COMPARISON',serial(output),flush=True)


if __name__=='__main__':run()
