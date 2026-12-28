"""One fixed Gaussian-power/exponential physical fit per frozen data set.

This tests the physical baseline only. It does not execute the proposed
kernel protocol, choose hyperparameters with controls, or acquire QM.
"""
import argparse,json,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(case,root,protocol):
    host=host_identity()
    from scipy.optimize import brentq
    from matrix_core import atomic_json_write,sha256_file
    from matrix_engines.exppe_gaussian import ExpPEGaussianModel
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from matrix_kinetics.capture_radial_linear import fit_gaussian_power_pair
    from matrix_kinetics.capture_local_radial import SignedLocalRadialCorrection
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_pes import PairDistanceChart,EnvelopedHermiteResidual
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from refit_capture_shepard import ray_geometry
    c=next(x for x in json.loads(protocol.read_text())['cases'] if x['id']==case)
    source=Path(c['source']);container=Path(c['parameter_container'])
    if sha256_file(source)!=c['source_sha256'] or sha256_file(container)!=c['parameter_container_sha256']:
        raise ValueError('frozen inputs changed')
    d=np.load(source,allow_pickle=False);held=d['held'];ids=d['ids']
    train=np.setdiff1d(np.arange(len(ids)),held)
    fingerprint=lambda a:__import__('hashlib').sha256(json.dumps(a,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    if (fingerprint(ids[train].tolist())!=c['construction_ids_sha256'] or fingerprint(ids[held].tolist())!=c['excluded_ids_sha256']):
        raise ValueError('roles changed')
    xyz=d['xyz_angstrom'] if case=='ch3oh_oh' else d['xyz']
    y=d['observations'] if case=='ch3oh_oh' else np.column_stack((d['energies'][:,0],d['derivatives'][:,0]))
    frames=d['frames'];record=json.loads(container.read_text());projection=case!='ch3oh_oh';saved=None
    if projection:
        saved=SignedLocalRadialCorrection.from_dict(record);mapped=saved.common
    elif record['schema']=='matrix.engines.exppe_gaussian.v1':
        raw=ExpPEGaussianModel.from_dict(record);mapped=MappedExpPEGaussianModel(raw.atoms,(),raw)
    else:mapped=MappedExpPEGaussianModel.from_dict(record)
    from matrix_architect.capture_pair_seed import scaled_vdw_pair_references,CAPTURE_VDW_REFERENCE_SCALE
    weights=mapped.model.radial_site_weights
    center_atoms=mapped.model.atoms
    if weights is not None:
        indices=np.argmax(weights,axis=1)
        if not np.allclose(weights,np.eye(weights.shape[1])[indices],atol=1e-12,rtol=0):
            raise ValueError('mixed radial centers require declared radius provenance')
        center_atoms=tuple(center_atoms[i] for i in indices)
    pair_references,vdw_proof=scaled_vdw_pair_references(center_atoms,mapped.model.exppe_pairs[:,:2],scale=1.)
    groups=mapped.model.exppe_pairs[:,2];references=[]
    for group in range(len(mapped.model.epsilon_hartree)):
        values=pair_references[groups==group]
        if not len(values) or not np.allclose(values,values[0],rtol=0,atol=1e-12):
            raise ValueError('pair group mixes different qualified vdW references')
        references.append(float(values[0]))
    out=root/case;out.mkdir(parents=True,exist_ok=True)
    atomic_json_write(out/'vdw_references.json',dict(group_references_angstrom=references,repulsion_reference_scale=CAPTURE_VDW_REFERENCE_SCALE,repulsion_references_angstrom=(CAPTURE_VDW_REFERENCE_SCALE*np.array(references)).tolist(),pairs=vdw_proof,
        acquisition_points_changed=False,provider='matrix_architect.capture_pair_seed.scaled_vdw_pair_references'),allow_nan=False)
    req=dict(host=host,scope='physical baseline only; global residual absent',new_qm=0,
        source_sha256=sha256_file(source),parameters_sha256=sha256_file(container),
        driver_sha256=sha256_file(__file__),owner_sha256=sha256_file(sys.modules[fit_gaussian_power_pair.__module__].__file__),
        beta_per_angstrom=.5,exponent_per_angstrom=3.,reference_angstrom=references,repulsion_reference_scale=CAPTURE_VDW_REFERENCE_SCALE,regularization=1e-8,
        construction_count=len(train),excluded_count=len(held),energy_gate=1e-4,gradient_gate=1e-4,
        source_roles_unchanged=True,controls_used_for_selection=False,optimizer_calls_authorized=1)
    if (out/'request.json').exists():
        previous=json.loads((out/'request.json').read_text())
        if any(previous[k]!=v for k,v in req.items() if k!='driver_sha256'):raise ValueError('frozen run changed')
        atomic_json_write(out/'resume.json',dict(driver_sha256=req['driver_sha256'],coefficient_solve_repeated=False),allow_nan=False)
    else:atomic_json_write(out/'request.json',req,allow_nan=False)
    if (out/'fit_report.json').exists() and (out/'model.json').exists():
        raw=json.loads((out/'model.json').read_text())['parent']['pair']
        if projection:raw=raw['common']
        fitted=MappedExpPEGaussianModel.from_dict(raw)
        report=json.loads((out/'fit_report.json').read_text())
    else:
        started=time.monotonic()
        fitted,report=fit_gaussian_power_pair(mapped,xyz[train],frames[train],y[train],source_roles=['qm_training']*len(train),reference=references,repulsion_scale=CAPTURE_VDW_REFERENCE_SCALE,inversion_projection=projection)
        report['seconds']=time.monotonic()-started
        atomic_json_write(out/'fit_report.json',report,allow_nan=False)
    parent=SignedLocalRadialCorrection(fitted,saved.basis,np.zeros_like(saved.coefficients)) if projection else fitted
    fg=fitted.model.fragment_ids[:len(fitted.atoms)]
    pairs=tuple((int(i),int(j)) for i in np.flatnonzero(fg==0) for j in np.flatnonzero(fg==1))
    chart=PairDistanceChart(pairs);q=chart.features(xyz[train[:1]])
    zero=EnvelopedHermiteResidual(q,np.zeros((1,1,len(pairs))),np.zeros(2),np.ones(len(pairs)),0.,1.,
        reflection=(1.,)*len(pairs),envelope_indices=tuple(range(len(pairs))),envelope_feature_power=1)
    field=ScanCompletedPairInteraction(PairResidualInteraction(parent,chart,zero),())
    atomic_json_write(out/'model.json',field.to_dict(),allow_nan=False)
    view=out/'original_validation';view.mkdir(exist_ok=True)
    final=view/'pair_residual_scan_monotone';final.mkdir(exist_ok=True)
    shutil.copyfile(out/'model.json',final/'model.json')
    runtime=Path(__import__('matrix_kinetics').__file__).resolve().parent.parent
    if not (view/'pair_runtime').exists():(view/'pair_runtime').symlink_to(runtime)
    obs=view/'independent_capture';obs.mkdir(exist_ok=True)
    np.savez_compressed(obs/'qm_observations.npz',xyz_angstrom=xyz,frames=frames,observations=y,held=held,ids=ids)
    ref=Path('/Users/vincenzobarone/CodexRuns/bane-revision-20261209')
    for label in ('correct_pair_residual.py','complete_pair_scans.py','validate_corrected_pair.py'):shutil.copyfile(ref/label,view/label)
    with (view/'validator.log').open('w') as log:
        code=subprocess.run([sys.executable,str(view/'validate_corrected_pair.py')],stdout=log,stderr=subprocess.STDOUT).returncode
    validation=json.loads((final/'validation.json').read_text())
    base=Path('/Users/vincenzobarone/CodexRuns/bane-faithful-reference-20261211')
    reference=base/'reference/pair_residual_scan_monotone/model.json' if case=='ch3oh_oh' else base/case/'qualification/final_scan_complete/model.json'
    old=ScanCompletedPairInteraction.from_dict(json.loads(reference.read_text()));rays=[];seen=set()
    for patch in old.patches:
        members=tuple(patch.training_indices)
        if members in seen:continue
        seen.add(members);nodes=np.array(patch.electronic.record['radii'])
        rr=np.unique(np.r_[nodes,np.linspace(nodes[0],nodes[-1],2049)])
        def jets(r):
            x,f=ray_geometry(patch,{'xyz':xyz},np.atleast_1d(r));return field.predict_jets(x,f)
        values=jets(rr);g=values[:,1];roots=[]
        for j in np.flatnonzero(g[:-1]*g[1:]<0):roots.append(float(brentq(lambda r:float(jets(r)[0,1]),rr[j],rr[j+1],xtol=1e-11)))
        # Diagnostic inward extension, no QM labels and no fitting.
        inward=np.linspace(max(.5,.7*nodes[0]),nodes[0],129)
        xx,ff=ray_geometry(patch,{'xyz':xyz},inward)
        distance=np.linalg.norm(xx[:,fg==0,None]-xx[:,None,fg==1],axis=3).min(axis=(1,2))
        keep=distance>=.8;wall=field.predict_jets(xx[keep],ff[keep]) if keep.any() else np.empty((0,2))
        wall_report=dict(geometry_only=True,outside_qm_accuracy_qualification=True,sample_count=len(wall),
            minimum_interatomic_distance_angstrom=.8)
        if len(wall):wall_report.update(inward_energy_rise=float(wall[0,0]-wall[-1,0]),
            outward_derivative_negative_everywhere=bool(np.all(wall[:,1]<0)),maximum_energy_hartree=float(wall[:,0].max()))
        nodal=np.array(patch.electronic.record['radial']);expected=int(np.count_nonzero(nodal[:-1]*nodal[1:]<0))
        rays.append(dict(training_indices=list(members),derivative_roots=roots,nodal_sign_changes=expected,
            extra_sign_changes_detected=len(roots)>expected,inward_wall=wall_report))
    status=dict(completed=True,physical_baseline_only=True,global_residual_included=False,
        accuracy_pass=validation['sample_accuracy_pass'],force_identities_pass=validation['derivative_identity_checks_pass'],
        optimizer_converged=report['optimizer_converged'],rays=rays,validation=validation,
        released_for_vrc_or_md=False,source_unchanged=sha256_file(source)==c['source_sha256'],new_qm=0)
    atomic_json_write(out/'status.json',status,allow_nan=False)
    print(json.dumps(dict(case=case,training_E=validation['training_E'],training_G=validation['training_G'],
        control_E=validation['validation_E'],control_G=validation['validation_G'],forces=status['force_identities_pass'],rays=rays)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('case');p.add_argument('root',type=Path);p.add_argument('protocol',type=Path)
    a=p.parse_args();run(a.case,a.root.resolve(),a.protocol.resolve())
