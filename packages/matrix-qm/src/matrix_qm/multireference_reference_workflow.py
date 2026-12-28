"""KeyMaker native MC-DFT reference with an explicitly approved CAS extension.

An existing HF checkpoint supplies the unchanged geometry/basis carrier.
APOC retains the archived active span and appends selected target orbitals.
Only Gaussian computes the new electronic reference.
"""
import hashlib,json,os,re,shutil,socket
from pathlib import Path
import numpy as np
from .multireference_embedding_workflow import _save,_source,_native


def preserve_native_resume_seed(source,initial,*,metric,coefficients):
    """Keep the complete current native checkpoint, without parent re-projection.

    Native PostMC stores the intermediate orbitals in checkpoint record 634.
    The ordinary MO record 524 may still contain the initial guess. Reading
    this copy therefore requires Guess=Restart, not Guess=Read.
    """
    source=Path(source);initial=Path(initial)
    residual=float(np.max(abs(coefficients.T@metric@coefficients-np.eye(coefficients.shape[1]))))
    if residual>2e-6:raise ValueError('native continuation seed lost AO-metric orthogonality')
    shutil.copyfile(source,initial)
    fingerprint=hashlib.sha256(source.read_bytes()).hexdigest()
    if hashlib.sha256(initial.read_bytes()).hexdigest()!=fingerprint:
        raise RuntimeError('native continuation checkpoint copy differs')
    return dict(native_checkpoint_preserved_bitwise=True,initial_checkpoint_sha256=fingerprint,
        metric_orthonormality_residual=residual,parent_active_space_reprojected=False,
        new_electronic_solves=0)



def native_continuation_route(route):
    """Read the native intermediate state, including its own basis and frame.

    ChkSCF(1) updates record 634 through ChkPnt(4); it does not refresh the
    ordinary MO record used by Guess=Read. Guess=Restart invokes ChkSCF(3)
    and restores the current coefficients with their saved geometry/basis.
    """
    pattern=r'\bGuess\s*=\s*(Read|Restart)\b'
    if len(re.findall(pattern,route,re.IGNORECASE))!=1:
        raise ValueError('native continuation requires one plain Guess=Read or Guess=Restart')
    return re.sub(pattern,'Guess=Restart',route,flags=re.IGNORECASE)


def prepare_native_reference_input(template,output,*,old_state_weights,route,state_weights,
        initial_checkpoint,threads,memory_gb,link_substitutions):
    """Preserve the complete geometry/basis body, replacing only the SA footer."""
    text=Path(template).read_text();body=text.split('\n0 1\n',1)[1]
    lines=body.rstrip().splitlines();last=[float(x.replace('D','E')) for x in lines[-1].split()]
    if len(last)!=len(old_state_weights) or not np.allclose(last,old_state_weights,atol=1e-14,rtol=0):
        raise ValueError('explicit archived state-weight footer required')
    if not state_weights or any(x<=0 for x in state_weights) or abs(sum(state_weights)-1)>1e-12:
        raise ValueError('positive normalized common state weights required')
    body='\n'.join(lines[:-1]).rstrip()+'\n\n'
    result=''.join(f'%Subst {link} {folder}/\n' for link,folder in link_substitutions.items())
    result+=f'%OldChk={initial_checkpoint}\n%Chk=state.chk\n%Rwf=state.rwf\n%NProcShared={threads}\n%Mem={memory_gb}GB\n'
    result+=route+'\n\nApproved active-space extension of native MC reference\n\n0 1\n'+body
    result+=' '.join(f'{w:.17g}' for w in state_weights)+'\n\n'
    output=Path(output)
    if output.exists() and output.read_text()!=result:raise ValueError('never rewrite a prepared reference input')
    output.write_text(result)
    return dict(geometry_basis_body_sha256=hashlib.sha256(body.encode()).hexdigest(),input_sha256=hashlib.sha256(result.encode()).hexdigest())


def run_multireference_reference_workflow(request):
    from matrix_core import resolve_keymaker_protocol
    from matrix_gaussian.jobs import formchk_checkpoint
    from matrix_gaussian.scf_checkpoint import (export_gaussian_checkpoint_faf,import_gaussian_checkpoint_faf,
        read_gaussian_binary_arrays,replace_gaussian_binary_arrays)
    from matrix_apoc.multiconfigurational_embedding import (read_cas_packet,project_embedded_active_space,
        ao_context,match_extended_reference_states,minimal_transition_subspace,
        order_reference_transitions,transport_complete_orbital_reference)
    if request.get('schema')!='matrix.qm.multireference_reference_request.v1':raise ValueError('identified MC reference request required')
    if socket.getfqdn()!=request['authorized_host']:raise RuntimeError('verify the explicitly authorized compute host')
    protocol_id=request.get('keymaker_protocol_id','qm-multireference-reference.v1')
    if protocol_id not in ('qm-multireference-reference.v1','qm-multireference-reference.v2'):
        raise ValueError('unsupported multireference reference protocol')
    protocol=resolve_keymaker_protocol(protocol_id)
    if protocol_id.endswith('.v2'):
        from matrix_gaussian.mc_integral_execution import native_direct_mc_route
        request=dict(request,mc_route=native_direct_mc_route(request['mc_route']))
    root=Path(request['run_directory']);root.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(root/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ref=request['reference'];ref_fchk=_source(ref['fchk'])
    for spec in ref['state_files']:_source(spec)
    reference=read_cas_packet(ref['directory'],ref_fchk,state_count=ref['state_count'])
    if 'result' in ref:
        reference=order_reference_transitions(reference,json.loads(_source(ref['result']).read_text()),
            request['reference_excited_state_labels'])
    projection_reference=reference
    selection=None
    if 'active_space_selection' in request:
        if request['additional_target_mo_indices_zero_based']:
            raise ValueError('select a compact parent space or append orbitals, not both')
        rotation,selection=minimal_transition_subspace(reference['ground_active_density'],reference['transitions'],
            parent_electrons=2*reference['records'][0]['ne'],**request['active_space_selection'])
        projection_reference=dict(reference,active=reference['active']@rotation)
        if request['CAS']!=[2*selection['retained_occupied'],rotation.shape[1]]:
            raise ValueError('declared compact CAS differs from its common departure/arrival space')
    source=_source(request['seed_checkpoint']);template=_source(request['template'])
    out=root/'projection';out.mkdir(exist_ok=True);carrier=out/'carrier.fchk';faf=out/'carrier.faf';initial=out/'initial.chk'
    if not carrier.exists():formchk_checkpoint(source,carrier,executable=request['formchk_executable'])
    molecule,transform,blocks=ao_context(carrier)
    n=int(blocks['Number of basis functions'])
    fchk_coefficients=np.asarray(blocks['Alpha MO coefficients']).reshape(n,n,order='F')
    restart_qualification=None
    if request.get('native_checkpoint_continuation',False):
        from matrix_gaussian.checkpoint_continuation import qualify_native_restart_checkpoint
        restart_qualification=qualify_native_restart_checkpoint(source,out/'intermediate_restart.hex',
            rwfdump_executable=Path(request['formchk_executable']).with_name('rwfdump'))
        if restart_qualification['nbasis']!=n:raise ValueError('intermediate restart basis rank differs')
        # The carrier is for AO/state assignment only. Its ordinary MOs must
        # never replace record 634, whose own geometry is restored natively.
        native=fchk_coefficients
    else:
        if not faf.exists():export_gaussian_checkpoint_faf(source,faf,formchk_executable=request['formchk_executable'])
        native=read_gaussian_binary_arrays(faf,labels=['ALPHA MO COEFFICIENTS'])['ALPHA MO COEFFICIENTS'].values.reshape(n,n).T
        if np.max(abs(native-fchk_coefficients))>1e-7:raise ValueError('FAF/FCHK orbital frames differ')
    if not initial.exists():
        if request.get('native_checkpoint_continuation',False):
            if not request.get('continuation_provenance'):
                raise ValueError('explicit native checkpoint continuation provenance required')
            audit=preserve_native_resume_seed(source,initial,metric=molecule.intor_symmetric('int1e_ovlp'),
                coefficients=transform@native)
            audit['continuation_provenance']=request['continuation_provenance']
            audit['native_intermediate_restart']=restart_qualification
        else:
            orbitals,audit=project_embedded_active_space(projection_reference,carrier,cas=request['CAS'],
                solute_indices=request['solute_indices'],native_mo_coefficients=native,
                additional_target_mo_indices=request['additional_target_mo_indices_zero_based'])
            update=out/'orbital_update.faf'
            replace_gaussian_binary_arrays(faf,update,{'ALPHA MO COEFFICIENTS':orbitals.ravel(order='F')},selected_only=True)
            shutil.copyfile(source,initial)
            import_gaussian_checkpoint_faf(update,initial,unfchk_executable=request['unfchk_executable'])
            checked=out/'checked.faf';export_gaussian_checkpoint_faf(initial,checked,formchk_executable=request['formchk_executable'])
            values=read_gaussian_binary_arrays(checked,labels=['ALPHA MO COEFFICIENTS'])['ALPHA MO COEFFICIENTS'].values
            error=float(np.max(abs(values-orbitals.ravel(order='F'))))
            if error>1e-12:raise RuntimeError('native orbital checkpoint transfer lost float64 closure')
            audit.update(native_transfer_maximum_error=error,initial_checkpoint_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),
                active_space_selection=selection)
        _save(out/'qualification.json',audit)
    elif not (out/'qualification.json').exists():raise RuntimeError('existing checkpoint has no qualified projection record')
    mc=root/'MC';mc.mkdir(exist_ok=True)
    prepared=prepare_native_reference_input(template,mc/'gauin.gjf',old_state_weights=request['old_state_weights'],
        route=(native_continuation_route(request['mc_route']) if request.get('native_checkpoint_continuation',False)
            else request['mc_route']),state_weights=request['state_weights'],initial_checkpoint=initial,
        threads=request['threads_per_job'],memory_gb=request['mc_memory_gb'],link_substitutions=request['link_substitutions'])
    status=dict(schema='matrix.qm.multireference_reference_result.v1',status='PREPARED',host=socket.getfqdn(),
        keymaker_protocol_id=protocol.protocol_id,keymaker_protocol_sha256=protocol.sha256,
        integral_execution='native_direct' if protocol_id.endswith('.v2') else 'supplied_native_route',
        CAS=request['CAS'],state_weights=request['state_weights'],prepared=prepared)
    _save(root/'status.json',status)
    if 'full_diag_configuration_source' in request:
        from matrix_apoc.genealogical_ci import write_gaussian_full_diag_spin_map
        evidence=write_gaussian_full_diag_spin_map(_source(request['full_diag_configuration_source']),
            mc/'matrix_mc_guga_map.dat',electrons=request['CAS'][0],orbitals=request['CAS'][1])
        _save(mc/'full_diag_spin_map.json',evidence)
    if request.get('prepare_only',False):return status
    status['status']='ADMITTED_OR_WAITING_FOR_RESOURCES';_save(root/'status.json',status)
    try:
        _native(mc,request,request['mc_memory_gb'])
    except Exception as error:
        status.update(status='PRESERVED_FOR_REVIEW',error=str(error),checkpoints_preserved=True)
        _save(root/'status.json',status)
        raise
    final_fchk=mc/'state.fchk'
    formchk_checkpoint(mc/'state.chk',final_fchk,executable=request['formchk_executable'])
    target=read_cas_packet(mc,final_fchk,state_count=len(request['state_weights']))
    orbital_reference=transport_complete_orbital_reference(molecule,transform@native,target['molecule'])
    assignment=match_extended_reference_states(reference,target,solute_indices=request['solute_indices'],
        reference_labels=request['reference_excited_state_labels'],orbital_reference_coefficients=orbital_reference,
        additional_transitions=request['additional_transition_references'],minimum_overlap=request['minimum_state_overlap'],
        minimum_margin=request['minimum_assignment_margin'])
    matches=re.findall(request['energy_record_pattern'],(mc/'gauin.log').read_text())
    if len(matches)!=len(request['state_weights']):raise ValueError('complete native MC energy manifold required')
    energies=np.asarray([float(x[request['energy_record_column']].replace('D','E')) for x in matches])
    excitation={label:float((energies[root-1]-energies[0])*27.211386245988) for label,root in assignment['native_root_by_label'].items()}
    status.update(status='PASS' if assignment['accepted'] else 'ASSIGNMENT_REVIEW_REQUIRED',assignment=assignment,
        total_energies_hartree=energies.tolist(),excitation_energies_ev=excitation,
        new_electronic_references=1,source_checkpoint_preserved=hashlib.sha256(source.read_bytes()).hexdigest()==request['seed_checkpoint']['sha256'])
    _save(root/'result.json',status);_save(root/'status.json',status)
    return status
