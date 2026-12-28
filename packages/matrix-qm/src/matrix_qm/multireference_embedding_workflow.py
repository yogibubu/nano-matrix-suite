"""KeyMaker native Gaussian CAS-PDFT embedding queue with independent references.

Each molecular queue depends on its own qualified vacuum reference only.
One native HF/projection stage may overlap one MC stage; active jobs and
completed checkpoints are never restarted by the queue.
"""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import time
import numpy as np


def _save(path,data):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2));temporary.replace(path)


def _source(record):
    p=Path(record['path'])
    if hashlib.sha256(p.read_bytes()).hexdigest()!=record['sha256']:raise ValueError(f'input fingerprint mismatch: {p}')
    return p


def prepare_native_embedding_inputs(template,root,*,hf_route,mc_route,state_weights,
        threads,hf_memory_gb,mc_memory_gb,link_substitutions):
    """Preserve the approved geometry, basis and MM-charge body verbatim."""
    root=Path(root);body=Path(template).read_text().split('\n0 1\n',1)[1]
    if not state_weights or abs(sum(state_weights)-1)>1e-12:raise ValueError('normalized common SA state weights required')
    hf=root/'HF';mc=root/'MC';hf.mkdir(parents=True,exist_ok=True);mc.mkdir(exist_ok=True)
    initial=root/'projection/initial.chk'
    inputs={hf:('%Chk=state.chk\n%Rwf=state.rwf\n'+f'%NProcShared={threads}\n%Mem={hf_memory_gb}GB\n'+hf_route+'\n\nNative embedded HF reference\n\n0 1\n'+body),
        mc:(''.join(f'%Subst {link} {directory}/\n' for link,directory in link_substitutions.items())+
            f'%OldChk={initial}\n%Chk=state.chk\n%Rwf=state.rwf\n%NProcShared={threads}\n%Mem={mc_memory_gb}GB\n'+mc_route+
            '\n\nNative state-averaged CAS-PDFT embedding\n\n0 1\n'+body.rstrip()+'\n\n'+' '.join(f'{x:.17g}' for x in state_weights)+'\n\n')}
    for folder,text in inputs.items():
        p=folder/'gauin.gjf'
        if p.exists() and p.read_text()!=text:raise ValueError('restart cannot change an approved native input')
        if not p.exists():p.write_text(text)
    return hf,mc


def _native(folder,request,memory_gb):
    from matrix_core import CalculationResources,authorize_calculation_launch
    from matrix_gaussian.jobs import prepare_gaussian_launch_plan,run_gaussian_job,gaussian_completed_normally
    if request.get('keymaker_protocol_id') in (
            'qm-multireference-reference.v2','qm-multireference-embedding.v2'):
        from matrix_gaussian.mc_integral_execution import validate_native_direct_mc_input
        validate_native_direct_mc_input(folder/'gauin.gjf')
    log=folder/'gauin.log'
    if log.exists():
        if gaussian_completed_normally(log):return
        raise RuntimeError(f'existing native job must be preserved and explicitly resumed: {folder}')
    reserve=request['resource_guard']['free_memory_reserve_gb']
    while True:
        if Path('/proc/meminfo').exists():
            available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))/1024**2
        else:
            import psutil
            available=psutil.virtual_memory().available/1024**3
        if available>memory_gb+reserve and os.getloadavg()[0]<request['resource_guard']['maximum_load_fraction']*os.cpu_count():break
        time.sleep(10)
    resources=CalculationResources(process_count=1,threads_per_process=request['threads_per_job'],memory_per_job_gb=memory_gb)
    env=dict(os.environ,GAUSS_SCRDIR=str(folder/'scratch'),OPENBLAS_NUM_THREADS='1')
    (folder/'scratch').mkdir(exist_ok=True)
    # Admission and execution must use the same local platform identity.
    # The workflow has already checked the explicitly authorized FQDN.
    plan=prepare_gaussian_launch_plan(folder,resources=resources,executable=request['executable'],input_path=folder/'gauin.gjf')
    authorization=authorize_calculation_launch(plan,approved_plan_sha256=plan.sha256,authorized_by=request['authorization'])
    result=run_gaussian_job(folder,executable=request['executable'],input_path=folder/'gauin.gjf',resources=resources,launch_authorization=authorization,env=env)
    if result.exit_code or not gaussian_completed_normally(log):raise RuntimeError(f'native Gaussian stage incomplete: {folder}')


def _prepare_case(case,request,reference):
    from matrix_gaussian.jobs import formchk_checkpoint
    from matrix_gaussian.scf_checkpoint import export_gaussian_checkpoint_faf,import_gaussian_checkpoint_faf,read_gaussian_binary_arrays,replace_gaussian_binary_arrays
    from matrix_apoc.multiconfigurational_embedding import project_embedded_active_space
    root=Path(case['run_directory']);template=_source(case['geometry_basis_charge_template'])
    hf,mc=prepare_native_embedding_inputs(template,root,hf_route=request['hf_route'],mc_route=request['mc_route'],state_weights=request['state_weights'],
        threads=request['threads_per_job'],hf_memory_gb=request['hf_memory_gb'],mc_memory_gb=request['mc_memory_gb'],link_substitutions=request['link_substitutions'])
    _native(hf,request,request['hf_memory_gb'])
    out=root/'projection';out.mkdir(exist_ok=True);fchk=out/'hf.fchk';faf=out/'hf.faf';initial=out/'initial.chk'
    if not fchk.exists():formchk_checkpoint(hf/'state.chk',fchk,executable=request['formchk_executable'])
    if not faf.exists():export_gaussian_checkpoint_faf(hf/'state.chk',faf,formchk_executable=request['formchk_executable'])
    if not initial.exists():
        native=read_gaussian_binary_arrays(faf,labels=['ALPHA MO COEFFICIENTS'])['ALPHA MO COEFFICIENTS'].values
        n=int(np.sqrt(len(native)));native=native.reshape(n,n).T
        orbitals,report=project_embedded_active_space(reference,fchk,cas=request['CAS'],solute_indices=request['solute_indices'],native_mo_coefficients=native)
        update=out/'orbital_update.faf';replace_gaussian_binary_arrays(faf,update,{'ALPHA MO COEFFICIENTS':orbitals.ravel(order='F')},selected_only=True)
        shutil.copyfile(hf/'state.chk',initial)
        import_gaussian_checkpoint_faf(update,initial,unfchk_executable=request['unfchk_executable'])
        checked=out/'initial_checked.faf';export_gaussian_checkpoint_faf(initial,checked,formchk_executable=request['formchk_executable'])
        values=read_gaussian_binary_arrays(checked,labels=['ALPHA MO COEFFICIENTS'])['ALPHA MO COEFFICIENTS'].values
        error=float(np.max(abs(values-orbitals.ravel(order='F'))))
        if error>1e-12:raise RuntimeError('native binary orbital transfer failed float64 closure')
        report.update(native_binary_transfer_error=error,initial_checkpoint_sha256=hashlib.sha256(initial.read_bytes()).hexdigest())
        _save(out/'qualification.json',report)
    if not (out/'qualification.json').exists():raise RuntimeError('prepared checkpoint has no qualified projection record')
    return root,hf,mc,fchk


def run_multireference_embedding_workflow(request):
    from matrix_core import resolve_keymaker_protocol
    from matrix_apoc.multiconfigurational_embedding import read_cas_packet,match_embedded_cas_states,order_reference_transitions
    if request.get('schema')!='matrix.qm.multireference_embedding_request.v1':raise ValueError('identified MC embedding queue required')
    if socket.getfqdn()!=request['authorized_host']:raise RuntimeError('verify the explicitly authorized compute host before acquisition')
    root=Path(request['run_directory']);root.mkdir(parents=True,exist_ok=True)
    lock=(root/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol_id=request.get('keymaker_protocol_id','qm-multireference-embedding.v1')
    if protocol_id not in ('qm-multireference-embedding.v1','qm-multireference-embedding.v2'):
        raise ValueError('unsupported multireference embedding protocol')
    protocol=resolve_keymaker_protocol(protocol_id)
    if protocol_id.endswith('.v2'):
        from matrix_gaussian.mc_integral_execution import native_direct_mc_route
        request=dict(request,mc_route=native_direct_mc_route(request['mc_route']))
    ref=request['reference'];fchk=_source(ref['fchk']);_source(ref['result'])
    for record in ref['state_files']:_source(record)
    reference=read_cas_packet(ref['directory'],fchk,state_count=len(request['state_weights']))
    vacuum=json.loads(Path(ref['result']['path']).read_text())
    if vacuum['status']!='PASS':raise ValueError('same-molecule qualified vacuum reference required')
    reference=order_reference_transitions(reference,vacuum,request['excited_state_labels'])
    if reference['records'][0]['ncas']!=request['CAS'][1] or 2*reference['records'][0]['ne']!=request['CAS'][0]:raise ValueError('CAS differs from the qualified reference')
    if not request['cases'] or len({x['id'] for x in request['cases']})!=len(request['cases']):raise ValueError('nonempty independent unique embedding cases required')
    statusfile=root/'status.json';status=dict(status='RUNNING',host=socket.getfqdn(),
        keymaker_protocol_id=protocol.protocol_id,keymaker_protocol_sha256=protocol.sha256,
        integral_execution='native_direct' if protocol_id.endswith('.v2') else 'supplied_native_route',cases={})
    _save(statusfile,status)
    def prepare_case(case):
        try:return _prepare_case(case,request,reference)
        except Exception as error:return error
    with ThreadPoolExecutor(max_workers=1) as preparation:
        cases=request['cases'];future=preparation.submit(prepare_case,cases[0])
        for i,case in enumerate(cases):
            prepared=future.result()
            if i+1<len(cases):future=preparation.submit(prepare_case,cases[i+1])
            if isinstance(prepared,Exception):
                status['cases'][case['id']]=dict(status='PREPARATION_REVIEW_REQUIRED',error=str(prepared));_save(statusfile,status);continue
            work,hf,mc,carrier=prepared
            status.update(active_case=case['id']);_save(statusfile,status)
            try:
                resultfile=work/'result.json'
                if resultfile.exists():result=json.loads(resultfile.read_text())
                else:
                    _native(mc,request,request['mc_memory_gb'])
                    target=read_cas_packet(mc,carrier,state_count=len(request['state_weights']))
                    order,assignment=match_embedded_cas_states(reference,target,solute_indices=request['solute_indices'],
                        minimum_overlap=request['minimum_state_overlap'],minimum_margin=request['minimum_assignment_margin'])
                    matches=re.findall(request['energy_record_pattern'],(mc/'gauin.log').read_text())
                    if len(matches)!=len(request['state_weights']):raise ValueError('complete native MC energy manifold required')
                    energies=np.array([float(x[request['energy_record_column']].replace('D','E')) for x in matches])
                    excitation={name:float((energies[j+1]-energies[0])*27.211386245988) for name,j in zip(request['excited_state_labels'],order)}
                    result=dict(status='PASS' if assignment['accepted'] else 'ASSIGNMENT_REVIEW_REQUIRED',id=case['id'],assignment=assignment,
                        excitation_energies_ev=excitation,total_energies_hartree=energies.tolist(),
                        solvent_shifts_ev={k:v-vacuum['excitation_energies_ev'][k] for k,v in excitation.items()},
                        MC_checkpoint_sha256=hashlib.sha256((mc/'state.chk').read_bytes()).hexdigest())
                    _save(resultfile,result)
                status['cases'][case['id']]=result;_save(statusfile,status)
            except Exception as error:
                status['cases'][case['id']]=dict(status='STOPPED_FOR_QUALIFICATION',error=str(error));_save(statusfile,status)
    status.update(status='COMPLETE' if all(x['status']=='PASS' for x in status['cases'].values()) else 'COMPLETED_WITH_REVIEW_REQUIRED',active_case=None)
    _save(statusfile,status);return status
