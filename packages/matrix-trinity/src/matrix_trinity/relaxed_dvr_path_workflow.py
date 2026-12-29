"""KeyMaker finite relaxed-DVR acquisition, independent of molecular identity.

Only identified existing force fields, a finite approved amplitude plan and
explicit Gaussian controls are accepted. SMITH owns coordinates, LINK owns
transverse relaxation, and the sparse analytic-fit owner owns interpolation.
"""
from dataclasses import replace
import fcntl
import hashlib
import json
from pathlib import Path
import socket
import numpy as np
from matrix_chem import preprocess_to_enriched_xyz,write_validation_section,read_enriched_xyz,read_molecular_symmetry
from matrix_core import replace_section,resolve_keymaker_protocol
from matrix_smith import write_gicforge_build_sections,retained_sonic_definition,gic_definition_section_lines,evaluate_gic_values
from matrix_smith import build_gic_b_matrix
from matrix_dvr.field_symmetry import qualify_reflected_path
from matrix_link.optimizer import coordinate_model_from_xyzin,GeometryEvaluationService,OptimizerSettings
from matrix_link.optimizer import OptimizerEvaluation
from matrix_link.scan import QMScanBackend,read_point_result
from matrix_link.scan_restart import accepted_scan_checkpoint,prepare_relaxed_scan_continuation,scan_continuation_evaluations,curvilinear_scan_seed
from matrix_qm import cartesian_normal_modes_from_hessian
from .vibronic_gaussian import read_gaussian_vibronic_data,align_gaussian_vibronic_data
from .vibronic_workflow import vibronic_json_value
from .promoted_esalc import promoted_out_of_plane_definition,transport_frozen_esalc_definition
from .dvr_path_acquisition import ElectronicAcquisitionBudget,acquire_relaxed_dvr_point,qualify_frozen_dvr_constraint,qualify_reused_relaxed_dvr_point,acquire_vertical_dvr_points

BOHR_A=.529177210903


def _write(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(vibronic_json_value(value),indent=2));temporary.replace(path)


def _source(record):
    path=Path(record['path']);digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=record['sha256']:raise ValueError(f'input fingerprint mismatch: {path}')
    return path


def _write_xyz(path,atomic_numbers,coordinates):
    from matrix_chem.topology.elements import atomic_symbol
    symbols=[atomic_symbol(int(z)) for z in atomic_numbers]
    path.write_text(str(len(symbols))+'\nApproved constrained internal-coordinate path\n'+'\n'.join(
        f'{s} {a:.15f} {b:.15f} {c:.15f}' for s,(a,b,c) in zip(symbols,coordinates))+'\n')


def prepare_relaxed_dvr_path(request):
    if request.get('schema')!='matrix.trinity.relaxed_dvr_path_request.v1':
        raise ValueError('identified relaxed DVR path request required')
    if socket.gethostname()!=request['authorized_host']:
        raise RuntimeError('electronic acquisition requires the explicitly authorized compute host')
    root=Path(request['run_directory']);root.mkdir(parents=True,exist_ok=True)
    ground_path=_source(request['ground_state']);raw=read_gaussian_vibronic_data(ground_path)
    unstable=request['unstable_state'];path=_source(unstable)
    if unstable['format']=='gaussian_fchk':saddle=read_gaussian_vibronic_data(path)
    elif unstable['format']=='trinity_cartesian_field_npz':
        with np.load(path) as a:
            saddle=dict(raw,coordinates_bohr=a['coordinates_angstrom']/BOHR_A,
                hessian_hartree_per_bohr2=a['hessian_hartree_per_bohr2'],
                gradient_hartree_per_bohr=a['gradient_hartree_per_bohr'],electronic=None)
    else:raise ValueError('unsupported existing electronic force-field format')
    plan=json.loads(_source(request['approved_plan']).read_text())
    approved_point_limit=plan.get('maximum_gradient_evaluations_per_geometry',plan.get('maximum_electronic_gradient_evaluations_per_profile_point'))
    approved_total=plan.get('maximum_gradient_evaluations_total',plan.get('maximum_electronic_gradient_evaluations_total'))
    if (request['maximum_gradient_evaluations_per_geometry']!=approved_point_limit
            or request['maximum_gradient_evaluations_total']!=approved_total):
        raise ValueError('request cannot change the approved finite electronic budget')
    amplitudes=np.array(plan['Q_values_angstrom_sqrt_amu'],float)
    order=request['point_order']
    if amplitudes.ndim!=1 or np.any(np.diff(amplitudes)<=0) or sorted(order)!=list(range(len(amplitudes))):
        raise ValueError('finite ordered amplitudes and a complete explicit acquisition order required')
    seed=_source(request['initial_scf_checkpoint']);basis=_source(request['basis'])
    source=root/'S0.xyz';xyzin=root/'S0.xyzin'
    _write_xyz(source,raw['atomic_numbers'],raw['coordinates_bohr']*BOHR_A)
    if not xyzin.exists():preprocess_to_enriched_xyz(source,xyzin)
    if write_validation_section(xyzin,require_fragments=False).status!='PASS':raise RuntimeError('S0 ORACLE validation failed')
    definition=write_gicforge_build_sections(xyzin,symmetrize=True,symmetry_group='Cs',out_of_plane_model='soop')
    reference=np.array(definition.reference_coordinates_angstrom)
    target=dict(raw,coordinates_bohr=reference/BOHR_A)
    ground=align_gaussian_vibronic_data(raw,target);saddle=align_gaussian_vibronic_data(saddle,target)
    modes=cartesian_normal_modes_from_hessian(saddle['hessian_hartree_per_bohr2'],ground['masses_amu'],saddle['coordinates_bohr'])
    negative=np.flatnonzero(modes.frequencies_cm<0)
    if not len(negative):raise ValueError('the declared source has no imaginary mode')
    _,_,vectors=np.linalg.svd(saddle['coordinates_bohr']-np.average(saddle['coordinates_bohr'],axis=0,weights=ground['masses_amu']))
    selected=max(negative,key=lambda i:float(np.sum((modes.mass_weighted_modes[i]@vectors[-1])**2)))
    direction=modes.mass_weighted_modes[selected].ravel()
    rotation=np.array(align_gaussian_vibronic_data(raw,target)['alignment']['rotation'])
    prior=request['previous_work']
    if prior is not None:
        contract=json.loads(_source(prior['coordinate_contract']).read_text())
        old_direction=np.asarray(contract['contract']['cartesian_direction']).reshape(-1,3)@rotation
        if direction@((old_direction*np.sqrt(raw['masses_amu'])[:,None]).ravel())<0:direction=-direction
    definition,audit=promoted_out_of_plane_definition(definition,direction,raw['masses_amu'])
    definition=retained_sonic_definition(definition,retained_group='C1')
    symmetry=None
    if request.get('symmetry_reduction') is not None:
        if request['symmetry_reduction']!={'operation':'molecular_plane_reflection','independent_branch':'nonnegative'}:
            raise ValueError('declare the supported molecular-plane reflection explicitly')
        candidates=[]
        row=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=reference).rows)[audit['promoted_full_index']]
        for operation in read_molecular_symmetry(xyzin).operations:
            rotation_op=np.asarray(operation.rotation);permutation=np.asarray(operation.permutation)-1
            if np.linalg.det(rotation_op)>0 or not np.array_equal(permutation,np.arange(len(raw['masses_amu']))):continue
            try:
                candidate=qualify_reflected_path(reference,raw['masses_amu'],row,amplitudes,rotation_op,permutation)
            except ValueError:continue
            candidates.append(candidate)
        if len(candidates)!=1:raise ValueError('one qualified molecular-plane reflection of the physical coordinate is required')
        symmetry=candidates[0]
    settings=OptimizerSettings(**request['optimizer'])
    if not settings.freeze_inactive_sonic or settings.compute_final_hessian:
        raise ValueError('only the approved transverse gradient relaxation is supported')
    backend=QMScanBackend(**request['backend'],basis_file=basis,initial_scf_density_artifact=seed)
    return dict(root=root,request=request,plan=plan,amplitudes=amplitudes,definition=definition,audit=audit,
        raw=raw,rotation=rotation,settings=settings,backend=backend,
        source_imaginary_frequency_cm=float(modes.frequencies_cm[selected]),symmetry_reduction=symmetry)


def _point(ctx,index,xyz,seed):
    root=ctx['root']/f'Q{index:02d}';root.mkdir(exist_ok=True)
    definition=ctx['definition'];raw=ctx['raw'];audit=ctx['audit']
    source=root/'source.xyz';xyzin=root/'source.xyzin'
    if not source.exists():
        _write_xyz(source,raw['atomic_numbers'],xyz)
    if not xyzin.exists():
        preprocess_to_enriched_xyz(source,xyzin,cartesian_symmetrization='retain')
    # A failed preparation may leave its geometry file behind. Re-check it on
    # every call; file existence must never bypass chemical validation.
    if write_validation_section(xyzin,require_fragments=False).status!='PASS':raise RuntimeError('displaced ORACLE validation failed')
    if not (root/'seed.json').exists():
        _write(root/'seed.json',dict(path=str(seed)))
    rows=[line.split() for line in source.read_text().splitlines()[2:] if line.strip()]
    original=np.array([[float(x) for x in line[1:4]] for line in rows])
    moved,pose=transport_frozen_esalc_definition(definition,original,read_enriched_xyz(xyzin).coordinates_angstrom,raw['masses_amu'])
    replace_section(xyzin,'GIC',gic_definition_section_lines(moved));_write(root/'pose_transport.json',pose)
    model=coordinate_model_from_xyzin(xyzin,kind='sonic',coordinates=audit['transverse_labels'],sonic_definition=moved)
    return root,xyzin,model,pose,Path(json.loads((root/'seed.json').read_text())['path'])


def prepare_scan_bfgs_continuation(ctx,index,xyz,seed,*,previous=None,current=None,repair_legacy_seed=None,seed_policy='curvilinear',target_value=None):
    """Prepare one scan point from its own accepted BFGS state or its predecessor.

    Current-point secants take precedence. Re-centering preserves the frozen
    scalar GICs; the existing LINK owner verifies their pose and matrix identity.
    This function prepares data only and performs no electronic calculation.
    """
    record=current if current is not None else previous
    initial=None;matrix=None;proof=None;active_ctx=ctx;electronic_reference=None;seed_proof=None
    if seed_policy not in {'curvilinear','legacy_cartesian'}:
        raise ValueError('declare the curvilinear or preserved legacy scan seed policy')
    if record is not None:
        saved=accepted_scan_checkpoint(record['LINK_directory'])
        old=read_point_result(saved['result_path'])
        electronic_reference=OptimizerEvaluation(q=np.zeros(len(ctx['audit']['transverse_labels'])),
            coordinates_angstrom=np.asarray(old.backend_coordinates_angstrom),result=old)
        old_pose=json.loads(Path(record['pose_path']).read_text())
        seed=Path(saved['electronic_checkpoint'])
        if current is not None:
            xyz=(np.asarray(old.backend_coordinates_angstrom)-np.asarray(old_pose['translation_angstrom']))@np.asarray(old_pose['rotation']).T
            parent=ctx['root']/'continuations'/saved['hessian_sha256'][:16]
            parent.mkdir(parents=True,exist_ok=True)
            active_ctx=dict(ctx,root=parent)
        elif seed_policy=='curvilinear':
            promoted=ctx['audit']['promoted_full_index']
            requested=(float(evaluate_gic_values(ctx['definition'],coordinates_angstrom=xyz)[promoted])
                if target_value is None else float(target_value))
            original=(np.asarray(old.backend_coordinates_angstrom)-np.asarray(old_pose['translation_angstrom']))@np.asarray(old_pose['rotation']).T
            xyz,seed_proof=curvilinear_scan_seed(ctx['definition'],original,promoted,requested)
            # Keep every earlier input, including a failed Cartesian guess.
            digest=hashlib.sha256(np.round(xyz,12).tobytes()).hexdigest()[:16]
            parent=ctx['root']/'curvilinear_seeds'/digest;parent.mkdir(parents=True,exist_ok=True)
            active_ctx=dict(ctx,root=parent)
    elif seed_policy=='curvilinear':
        promoted=ctx['audit']['promoted_full_index']
        requested=(float(evaluate_gic_values(ctx['definition'],coordinates_angstrom=xyz)[promoted])
            if target_value is None else float(target_value))
        xyz,seed_proof=curvilinear_scan_seed(ctx['definition'],
            np.asarray(ctx['definition'].reference_coordinates_angstrom),promoted,requested)
        digest=hashlib.sha256(np.round(xyz,12).tobytes()).hexdigest()[:16]
        parent=ctx['root']/'curvilinear_seeds'/digest;parent.mkdir(parents=True,exist_ok=True)
        active_ctx=dict(ctx,root=parent)
    point,local,model,pose,seed=_point(active_ctx,index,xyz,seed)
    if record is not None:
        continuation_request=dict(
            schema='matrix.link.relaxed_scan_continuation_request.v2' if seed_policy=='curvilinear' else 'matrix.link.relaxed_scan_continuation_request.v1',same_point=current is not None,
            current=current,previous=previous,target_xyzin=str(local),source_pose=old_pose,target_pose=pose,
            repair_legacy_seed=repair_legacy_seed,seed_qualification=seed_proof)
        _write(point/'scan_continuation_request.json',continuation_request)
        prepared=prepare_relaxed_scan_continuation(continuation_request)
        _write(point/'scan_continuation_prepared.json',prepared)
        matrix=np.asarray(prepared['initial_hessian']);proof=prepared['qualification']
        electronic_reference,initial=scan_continuation_evaluations(prepared)
        _write(point/'bfgs_reuse_qualification.json',proof)
        if seed_proof is not None:_write(point/'curvilinear_seed_qualification.json',seed_proof)
    return dict(point=point,xyzin=local,model=model,pose=pose,seed=seed,
        initial_hessian=matrix,qualification=proof,initial_evaluation=initial,
        electronic_reference=electronic_reference)


def run_relaxed_dvr_path_workflow(request,*,prepare_only=False,report_only=False):
    if report_only:
        if prepare_only:raise ValueError('choose preparation or reporting, not both')
        from .dvr_path_report import report_relaxed_dvr_path
        return report_relaxed_dvr_path(request)
    root=Path(request['run_directory']);root.mkdir(parents=True,exist_ok=True)
    lock=(root/'acquisition.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ctx=prepare_relaxed_dvr_path(request);raw=ctx['raw'];definition=ctx['definition']
    amplitudes=ctx['amplitudes'];audit=ctx['audit'];index=audit['promoted_full_index'];direction=np.array(audit['normalized_mass_weighted_direction']).reshape(-1,3)
    masses=raw['masses_amu'];prior=request['previous_work'];oldpoints=[];forces=[];counts={}
    if prior is not None:
        oldpoints=json.loads(_source(prior['checkpoint']).read_text())['points']
        forces=json.loads(_source(prior['forces']).read_text());counts=json.loads(_source(prior['counts']).read_text())
        _source(prior['last_scf_checkpoint'])
    budget=ElectronicAcquisitionBudget(root/'electronic_budget.json',{str(i):request['maximum_gradient_evaluations_per_geometry'] for i in range(len(amplitudes))},
        total_limit=request['maximum_gradient_evaluations_total'],previous_counts=counts)
    reuse_bfgs=bool(request.get('reuse_bfgs_hessian',False))
    protocol=resolve_keymaker_protocol('sati-relaxed-dvr-path.v1')
    if reuse_bfgs:status_reuse_protocol=resolve_keymaker_protocol('link-relaxed-scan-hessian-continuation.v2')
    statusfile=root/'path_status.json'
    if statusfile.exists():
        status=json.loads(statusfile.read_text())
        if not np.array_equal(status['approved_amplitudes'],amplitudes):raise ValueError('restart changed approved physical amplitudes')
    else:
        status=dict(status='PREPARED',host=socket.gethostname(),approved_amplitudes=amplitudes.tolist(),points={},coordinate_audit=audit)
    if prior is not None:
        center_old=np.average(raw['coordinates_bohr']*BOHR_A,axis=0,weights=masses)
        center_new=np.average(np.array(definition.reference_coordinates_angstrom),axis=0,weights=masses)
        for old in oldpoints:
            if not old['converged']:continue
            xyz=(np.array(old['coordinates_angstrom'])-center_old)@ctx['rotation']+center_new
            i=int(np.argmin(abs(amplitudes-old['q_im'])))
            if status['points'].get(str(i),{}).get('status')=='PASS':continue
            native=min(forces,key=lambda x:np.max(abs(np.array(x['coordinates_angstrom'])-np.array(old['coordinates_angstrom']))))
            if np.max(abs(np.array(native['coordinates_angstrom'])-np.array(old['coordinates_angstrom'])))>1e-7:raise ValueError('no matching native force for saved point')
            qualification=qualify_reused_relaxed_dvr_point(definition=definition,promoted_index=index,target_value=amplitudes[i],coordinates_angstrom=xyz,
                energy_hartree=old['energy_hartree'],stored_force=native,rotation=ctx['rotation'],masses_amu=masses,direction_mass_weighted=direction,
                coordinate_tolerance=request['previous_coordinate_tolerance'],gradient_tolerance=ctx['settings'].gradient_tolerance)
            status['points'][str(i)]=dict(status='REUSED_COMPLETED' if qualification['status']=='PASS' else 'NEEDS_LINK_CONTINUATION',Q_actual=qualification['actual_coordinate'],Q_requested=float(amplitudes[i]),
                coordinates_angstrom=xyz.tolist(),energy_hartree=old['energy_hartree'],qualification=qualification,source=native['source_directory'])
    status.update(protocol_id=protocol.protocol_id,keymaker_protocol_sha256=protocol.sha256,
        request_sha256=hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest())
    if reuse_bfgs:status['scan_continuation_protocol']=dict(protocol_id=status_reuse_protocol.protocol_id,sha256=status_reuse_protocol.sha256)
    if prepare_only:
        probe=int(request['point_order'][1]);xyz=np.array(definition.reference_coordinates_angstrom)+amplitudes[probe]*direction/np.sqrt(masses)[:,None]
        if reuse_bfgs:
            prepared=prepare_scan_bfgs_continuation(ctx,probe,xyz,ctx['backend'].initial_scf_density_artifact)
            point,xyzin,model,pose,seed=(prepared[k] for k in ('point','xyzin','model','pose','seed'))
        else:point,xyzin,model,pose,seed=_point(ctx,probe,xyz,ctx['backend'].initial_scf_density_artifact)
        service=GeometryEvaluationService(xyzin_path=xyzin,run_dir=point/'preflight',coordinate_model=model,backend=ctx['backend'],settings=ctx['settings'])
        check=qualify_frozen_dvr_constraint(service,promoted_index=index,target_value=float(amplitudes[probe]))
        result=dict(status='PREPARED_NOT_LAUNCHED',constraint_qualification=check,pose_transport=pose,coordinate_audit=audit,
            source_imaginary_frequency_cm=ctx['source_imaginary_frequency_cm'],keymaker_protocol_sha256=protocol.sha256,
            symmetry_reduction=ctx['symmetry_reduction'],reused_point_qualification={k:v.get('qualification') for k,v in status['points'].items()})
        _write(root/'standard_protocol_preflight.json',result);return vibronic_json_value(result)
    previous_restart=None
    for i in request['point_order']:
        if ctx['symmetry_reduction'] is not None and i not in ctx['symmetry_reduction']['independent_indices']:continue
        if status['points'].get(str(i),{}).get('status') in {'PASS','REUSED_COMPLETED'}:
            if reuse_bfgs:
                previous_restart=status['points'][str(i)].get('bfgs_restart')
                if previous_restart is None:
                    old_point=root/f'Q{i:02d}'
                    previous_restart=dict(LINK_directory=str(old_point/'LINK'),
                        source_xyzin=str(old_point/'source.xyzin'),pose_path=str(old_point/'pose_transport.json'))
                accepted_scan_checkpoint(previous_restart['LINK_directory'])
            continue
        target=float(amplitudes[i]);seed=ctx['backend'].initial_scf_density_artifact
        if str(i) in status['points']:
            xyz=np.array(status['points'][str(i)]['coordinates_angstrom'])
            if prior is not None and str(i) in prior.get('scf_checkpoints_by_point',{}):
                seed=_source(prior['scf_checkpoints_by_point'][str(i)])
        elif prior is not None and counts.get(str(i),0) and forces:
            last=max(forces,key=lambda x:x['mtime'])
            center_old=np.average(raw['coordinates_bohr']*BOHR_A,axis=0,weights=masses)
            center_new=np.average(np.array(definition.reference_coordinates_angstrom),axis=0,weights=masses)
            xyz=(np.array(last['coordinates_angstrom'])-center_old)@ctx['rotation']+center_new
            seed=Path(prior['last_scf_checkpoint']['path'])
        elif status['points']:xyz=np.array(min(status['points'].values(),key=lambda x:abs(x['Q_requested']-target))['coordinates_angstrom'])
        else:xyz=np.array(definition.reference_coordinates_angstrom)
        actual=float(evaluate_gic_values(definition,coordinates_angstrom=xyz)[index])
        xyz+=(target-actual)*direction/np.sqrt(masses)[:,None]
        initial_hessian=None;initial_evaluation=None;reuse_proof=None;electronic_reference=None
        if reuse_bfgs:
            current=status['points'].get(str(i),{}).get('bfgs_restart')
            if current is None:
                old_point=root/f'Q{i:02d}'
                if (old_point/'LINK/optimizer_hessian.json').exists() and list((old_point/'LINK/points').glob('*.json')):
                    current=dict(LINK_directory=str(old_point/'LINK'),source_xyzin=str(old_point/'source.xyzin'),pose_path=str(old_point/'pose_transport.json'))
            prepared=prepare_scan_bfgs_continuation(ctx,i,xyz,seed,previous=previous_restart,current=current)
            point,xyzin,model,pose,seed=(prepared[k] for k in ('point','xyzin','model','pose','seed'))
            initial_hessian=prepared['initial_hessian'];initial_evaluation=prepared['initial_evaluation'];reuse_proof=prepared['qualification']
            electronic_reference=prepared['electronic_reference']
        else:point,xyzin,model,pose,seed=_point(ctx,i,xyz,seed)
        restart=dict(LINK_directory=str(point/'LINK'),source_xyzin=str(xyzin),pose_path=str(point/'pose_transport.json'))
        if reuse_bfgs:
            status['points'][str(i)]=dict(status='RUNNING',Q_requested=target,
                coordinates_angstrom=xyz.tolist(),bfgs_restart=restart)
        status.update(status='RUNNING_LINK',active_point=i);status.pop('error',None);_write(statusfile,status)
        try:
            cache=point/'LINK/optimizer_cache.jsonl'
            result=acquire_relaxed_dvr_point(xyzin_path=xyzin,run_dir=point/'LINK',coordinate_model=model,
                backend=replace(ctx['backend'],initial_scf_density_artifact=seed),settings=replace(ctx['settings'],resume=cache.exists() and cache.stat().st_size>0),
                acquisition_budget=budget,point_id=i,promoted_index=index,target_value=target,
                initial_hessian=initial_hessian,initial_evaluation=initial_evaluation,
                electronic_reference=electronic_reference,
                initial_hessian_source='previous-accepted-scan-BFGS' if initial_hessian is not None else 'metric-diagonal')
            if not result.converged:raise RuntimeError('LINK did not converge within the approved finite budget')
            restored=(result.final_coordinates_angstrom-np.asarray(pose['translation_angstrom']))@np.asarray(pose['rotation']).T
            status['points'][str(i)]=dict(status='PASS',Q_requested=target,
                Q_actual=float(evaluate_gic_values(definition,coordinates_angstrom=restored)[index]),coordinates_angstrom=restored.tolist(),
                energy_hartree=result.final_energy_hartree,LINK_summary=str(result.summary_path),gradient_evaluations=result.gradient_evaluations,
                bfgs_restart=restart,bfgs_reuse_qualification=reuse_proof)
            previous_restart=restart
            _write(statusfile,status)
        except Exception as error:
            status.update(status='STOPPED_FOR_QUALIFICATION',error=str(error));_write(statusfile,status);raise
    reduction=ctx['symmetry_reduction']
    if reduction is not None:
        r=np.asarray(reduction['rotation']);p=np.asarray(reduction['permutation'])
        for key,source_index in reduction['dependent_pairs'].items():
            source=status['points'][str(source_index)]
            geometry=np.asarray(source['coordinates_angstrom'])[p]@r.T
            actual=float(evaluate_gic_values(definition,coordinates_angstrom=geometry)[index])
            if abs(actual+source['Q_actual'])>1e-8:raise RuntimeError('reflected geometry did not negate the DVR coordinate')
            status['points'][key]=dict(status='SYMMETRY_REUSED',Q_requested=float(amplitudes[int(key)]),Q_actual=actual,
                coordinates_angstrom=geometry.tolist(),energy_hartree=source['energy_hartree'],source_point=source_index,
                source_kind='qualified molecular reflection; no electronic acquisition')
        status['symmetry_reduction']=reduction
    status.update(status='RELAXED_S0_PATH_COMPLETE',active_point=None);_write(statusfile,status)
    if request.get('vertical_stage') is not None:
        stage=request['vertical_stage']
        vertical=QMScanBackend(**stage['backend'],basis_file=ctx['backend'].basis_file,
            initial_scf_density_artifact=ctx['backend'].initial_scf_density_artifact)
        independent=status['points'] if reduction is None else {str(i):status['points'][str(i)] for i in reduction['independent_indices']}
        result=acquire_vertical_dvr_points(root=root/'vertical_states',points=independent,
            source_xyzin=root/'S0.xyzin',backend=vertical,maximum_jobs=stage['maximum_jobs'])
        result['symmetry_reduction']=reduction
        status.update(status=result['status'],vertical_states=result);_write(statusfile,status)
    return status
