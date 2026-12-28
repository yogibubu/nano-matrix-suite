"""KeyMaker/SATI thermal AH/VH spectra with interacting initial DVR and SAM.

Input fields are already transported and diabatized by their scientific owners.
Both copies of every promoted coordinate remain explicit in the thermal trace.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np
from .coupled_thermal_workflow import _keys
from .coupled_dvr_thermal import CoupledDVRThermalOperator,_real_hermitian
from .correlated_dvr_thermal import correlated_dvr_thermal_profile
from .quadratic_thermofield import (weighted_quadratic_thermofield_hamiltonian,
    weighted_linear_thermal_operator)
from .vibronic_workflow import vibronic_json_value


def assemble_correlated_operators(initial,final,optical,temperature,weights,budget,limits, *,
                                  allow_local_unstable_final=False):
    """Use one projected bath and both DVR copies for initial and final H."""
    _keys(initial,{'frequencies_cm','linear_cm','dvr_hamiltonian_cm',
        'dvr_mixed_potential_cm','dvr_mixed_momentum_imag_cm'},'initial fields')
    _keys(final,{'potential_cm','kinetic_cm','linear_couplings_cm','dvr_hamiltonian_cm',
        'dvr_mixed_potential_cm','dvr_mixed_momentum_imag_cm'},'final fields')
    _keys(optical,{'dvr_dipoles_au','sam_derivatives_au','representation'},'optical fields')
    if optical['representation']!='diabatic':raise ValueError('single-counted common diabatic optical fields required')
    weights=np.asarray(weights,dtype=np.int64)
    f=np.asarray(initial['frequencies_cm'],float);g0=np.asarray(initial['linear_cm'],float);nm=len(f)
    if f.ndim!=1 or g0.shape!=f.shape or np.any(f<=0) or not np.isfinite(f).all() or not np.isfinite(g0).all():
        raise ValueError('positive common SAM frequencies and complete initial forces required')
    h0=_real_hermitian(initial['dvr_hamiltonian_cm'],'initial DVR');nl=len(h0)
    hf=_real_hermitian(final['dvr_hamiltonian_cm'],'final DVR');ne=len(hf)//nl
    if ne<1 or len(hf)!=ne*nl:raise ValueError('initial/final physical DVR bases differ')
    q=np.asarray(final['potential_cm'],float).reshape(ne,nm,nm)
    p=np.asarray(final['kinetic_cm'],float).reshape(ne,nm,nm)
    g=np.asarray(final['linear_couplings_cm'],float).reshape(nm,ne,ne)
    if type(allow_local_unstable_final) is not bool:
        raise ValueError('explicit Boolean final-curvature policy required')
    if (not all(np.isfinite(a).all() for a in (q,p,g))
            or (nm and min(np.linalg.eigvalsh(p).ravel())<=0)):
        raise ValueError('finite SAM fields and positive final kinetic metric required')
    # Absorption prepares a Gibbs state of H0, not of Hfinal. The optional
    # local-response path retains signed final curvatures; it does not assert
    # a bound excited-state potential or a final thermal distribution.
    if nm and not allow_local_unstable_final and min(np.linalg.eigvalsh(q).ravel())<=0:
        raise ValueError('bounded complete SAM quadratic fields required; promote unstable coordinates')
    def mixed(packet,n):
        a=np.asarray(packet['dvr_mixed_potential_cm'],float).reshape(nm,n,n)
        b=np.asarray(packet['dvr_mixed_momentum_imag_cm'],float).reshape(nm,n,n)
        if (not np.isfinite(a).all() or not np.isfinite(b).all()
                or not np.allclose(a,a.swapaxes(1,2),atol=1e-10,rtol=0)
                or not np.allclose(b,-b.swapaxes(1,2),atol=1e-10,rtol=0)):
            raise ValueError('symmetric potential and real antisymmetric momentum factors required')
        return a,b
    qi,pi=mixed(initial,nl);qf,pf=mixed(final,ne*nl)
    mu=np.asarray(optical['dvr_dipoles_au'],float).reshape(ne,3,nl,nl)
    derivative=np.asarray(optical['sam_derivatives_au'],float).reshape(nm,ne,3)
    if not np.isfinite(mu).all() or not np.isfinite(derivative).all():raise ValueError('finite complete FC/HT fields required')
    # Translate the physical SAM coordinates to the same initial reference.
    h0=h0-np.einsum('k,kij->ij',g0/f,qi)
    hf=hf-np.einsum('k,kij->ij',g0/f,qf)
    mu=mu-np.einsum('k,kea,ij->eaij',g0/f,derivative,np.eye(nl))
    bath,basis,occupation=weighted_quadratic_thermofield_hamiltonian(f,np.zeros((ne,ne)),g,q,p,g0,
        temperature,weights,budget,**limits)
    zero=np.zeros((nm,1,1));zero[:,0,0]=g0
    initial_bath,_,_=weighted_quadratic_thermofield_hamiltonian(f,np.zeros((1,1)),zero,
        np.diag(f)[None,:,:],np.diag(f)[None,:,:],g0,temperature,weights,budget,**limits)
    physical=[];auxiliary=[]
    for k in range(nm):
        maps=[]
        for momentum in (False,True):
            c=np.zeros(2*nm);c[k]=np.sqrt(occupation[k]+1)
            c[nm+k]=(-1 if momentum else 1)*np.sqrt(occupation[k])
            cp=np.zeros(2*nm);cp[nm+k]=np.sqrt(occupation[k]+1)
            cp[k]=(-1 if momentum else 1)*np.sqrt(occupation[k])
            physical_matrix,_=weighted_linear_thermal_operator(c,weights,budget,momentum=momentum,**limits)
            auxiliary_matrix,_=weighted_linear_thermal_operator(cp,weights,budget,momentum=momentum,**limits)
            maps.append((physical_matrix,auxiliary_matrix))
        physical.append((maps[0][0],maps[1][0]));auxiliary.append((maps[0][1],maps[1][1]))
    imixed=[];fmixed=[];il=np.eye(nl);ief=np.eye(ne*nl)
    for k in range(nm):
        if np.any(qi[k]):
            imixed.append((np.kron(qi[k],il),physical[k][0]))
            fmixed.append((-np.kron(ief,qi[k]),auxiliary[k][0]))
        if np.any(qf[k]):fmixed.append((np.kron(qf[k],il),physical[k][0]))
        # P/i is real antisymmetric; two imaginary factors contribute -1.
        if np.any(pi[k]):
            imixed.append((-np.kron(pi[k],il),physical[k][1]))
            fmixed.append((np.kron(ief,pi[k]),auxiliary[k][1]))
        if np.any(pf[k]):fmixed.append((-np.kron(pf[k],il),physical[k][1]))
    prep=CoupledDVRThermalOperator(initial_bath,np.kron(h0,il)-np.kron(il,h0),1,
        mixed_terms=imixed,**limits)
    final_operator=CoupledDVRThermalOperator(bath,np.kron(hf,il)-np.kron(ief,h0),ne,
        mixed_terms=fmixed,**limits)
    mu_full=np.array([[np.kron(mu[e,a],il) for a in range(3)] for e in range(ne)])
    sam=[]
    for e in range(ne):
        rows=[]
        for a in range(3):
            c=np.r_[derivative[:,e,a]*np.sqrt(occupation+1),derivative[:,e,a]*np.sqrt(occupation)]
            matrix,_=weighted_linear_thermal_operator(c,weights,budget,**limits)
            rows.append(matrix)
        sam.append(rows)
    return prep,final_operator,h0,mu_full,sam,basis


def run_correlated_thermal_workflow(configuration, *, checkpoint_directory=None, status_callback=None,
        channel_indices=None,budget_selection=None):
    """Registered full-initial-thermal owner; molecular qualification stays explicit."""
    request=deepcopy(configuration)
    schema=request.get('schema')
    completed_version=schema=='matrix.trinity.coupled_thermal_request.v8'
    displaced_version=schema in {'matrix.trinity.coupled_thermal_request.v7','matrix.trinity.coupled_thermal_request.v8'}
    vg_version=schema in {'matrix.trinity.coupled_thermal_request.v6',
        'matrix.trinity.coupled_thermal_request.v7','matrix.trinity.coupled_thermal_request.v8','matrix.trinity.coupled_thermal_request.v13'}
    local_version=schema in {'matrix.trinity.coupled_thermal_request.v5',
        'matrix.trinity.coupled_thermal_request.v6','matrix.trinity.coupled_thermal_request.v7','matrix.trinity.coupled_thermal_request.v8','matrix.trinity.coupled_thermal_request.v13'}
    required={'schema','reference','pes_model','temperature_K','initial','final','optical',
        'motion_partition','qualifications','controls'}
    if local_version:required.add('final_curvature_policy')
    if displaced_version:required.add('state_basis')
    _keys(request,required,'request')
    models={'AH','VH','VG'} if vg_version else {'AH','VH'}
    if schema=='matrix.trinity.coupled_thermal_request.v13':models.add('AS')
    if schema not in {'matrix.trinity.coupled_thermal_request.v4',
            'matrix.trinity.coupled_thermal_request.v5',
            'matrix.trinity.coupled_thermal_request.v6',
            'matrix.trinity.coupled_thermal_request.v7','matrix.trinity.coupled_thermal_request.v8','matrix.trinity.coupled_thermal_request.v13'} or request['pes_model'] not in models:
        raise ValueError('identified supported full thermal request required; VG requires v6')
    policy=request.get('final_curvature_policy','require_positive')
    if policy not in {'require_positive','retain_in_local_response'}:
        raise ValueError('unknown final-curvature policy')
    allow_local=policy=='retain_in_local_response'
    reference=request['reference']
    _keys(reference,{'coordinate_basis_id','geometry_id','electronic_gauge_id','electronic_state_labels',
        'source_sha256','electronic_origins_cm'},'reference')
    if (not all(reference[k] for k in ('coordinate_basis_id','geometry_id','electronic_gauge_id','source_sha256'))
            or any(len(v)!=64 for v in reference['source_sha256'].values())):
        raise ValueError('identified common reference and source fingerprints required')
    gates={'fit','kinetic','dvr_basis','dvr_domain','joint_transport','joint_electronic_phase','single_counted_partition'}
    expected_gates={k:'PASS' for k in gates}
    harmonic_request=(vg_version and request['pes_model'] in {'VG','AS'}
        and request['motion_partition'].get('dvr_modes')==[])
    expected_basis={'type':'state_displaced','centre_rule':'initial_harmonic_force_balance'}
    if completed_version:expected_basis['source_completion']='exact_optical_residuals'
    if displaced_version and (not harmonic_request or request['state_basis']!=expected_basis):
        raise ValueError('v7 qualifies the state-displaced all-harmonic VG pilot first')
    if harmonic_request:
        expected_gates.update({k:'NOT_APPLICABLE' for k in ('fit','dvr_basis','dvr_domain')})
    if request['qualifications']!=expected_gates:raise ValueError('all independent molecular producer qualifications required')
    control=request['controls']
    _keys(control,{'grid_cm','sigma_cm','weights','budgets','maximum_states','maximum_bytes',
        'maximum_steps','checkpoint_steps','relative_l1_tolerance','basis_relative_l1_tolerance',
        'partition_relative_tolerance','purification_steps','purification_check_steps','purification_tolerance'},'controls')
    nm=len(request['initial']['frequencies_cm']);partition=request['motion_partition']
    ne=len(reference['electronic_origins_cm'])
    if request['pes_model']=='VG':
        from .quadratic_thermofield import diabatic_quadratic_potential
        frequency=np.asarray(request['initial']['frequencies_cm'],float)
        ne=len(reference['electronic_origins_cm'])
        coupling=np.asarray(request['final']['linear_couplings_cm'],float).reshape(nm,ne,ne)
        expected,_=diabatic_quadratic_potential(reference['electronic_origins_cm'],
            np.repeat(np.diag(frequency)[None],ne,axis=0),coupling)
        supplied=np.asarray(request['final']['potential_cm'],float).reshape(ne,nm,nm)
        kinetic=np.asarray(request['final']['kinetic_cm'],float).reshape(ne,nm,nm)
        if (not np.allclose(supplied,expected,atol=1e-7,rtol=0)
                or not np.allclose(kinetic,np.diag(frequency),atol=1e-7,rtol=0)):
            raise ValueError('VG requires the S0 SAM curvature and metric, with retained-state response removed once')
    _keys(partition,{'all_quantum_modes','harmonic_bath_modes','dvr_modes'},'motion partition')
    sam=partition['harmonic_bath_modes'];lam=partition['dvr_modes'];all_modes=partition['all_quantum_modes']
    harmonic=vg_version and request['pes_model'] in {'VG','AS'} and not lam
    if (len(sam)!=nm or len(lam)!=(0 if harmonic else 1)
            or len(set(sam+lam))!=len(sam+lam) or set(all_modes)!=set(sam+lam)):
        raise ValueError('every physical nuclear coordinate must appear exactly once')
    if harmonic:
        if (np.asarray(request['initial']['dvr_hamiltonian_cm']).shape!=(1,1)
                or np.asarray(request['final']['dvr_hamiltonian_cm']).shape!=(ne,ne)
                or any(np.any(np.asarray(request[part][name]))
                    for part in ('initial','final') for name in
                    ('dvr_mixed_potential_cm','dvr_mixed_momentum_imag_cm'))):
            raise ValueError('all-harmonic VG uses a scalar identity factor and no hidden DVR interactions')
    weights=control['weights'];budgets=control['budgets'];grid=np.asarray(control['grid_cm'],float)
    partial=channel_indices is not None
    if partial:
        if displaced_version:raise ValueError('distributed channel tasks use the original full correlated owner')
        selected=tuple(channel_indices)
        if (not selected or len(set(selected))!=len(selected)
                or any(isinstance(c,bool) or not isinstance(c,int) or not 0<=c<3 for c in selected)):
            raise ValueError('distinct optical channels from 0, 1, 2 required')
    elif budget_selection is not None:raise ValueError('partial budget selection requires an explicit channel task')
    if budget_selection is not None:
        if (not budget_selection or any(isinstance(b,bool) or not isinstance(b,int) or b not in budgets for b in budget_selection)
                or list(budget_selection)!=sorted(set(budget_selection))):
            raise ValueError('increasing selected budgets must belong to the unchanged acquisition plan')

    if (len(weights)!=2*nm or any(not isinstance(w,int) or isinstance(w,bool) or w<1 for w in weights)
            or not budgets or any(not isinstance(b,int) or isinstance(b,bool) or b<0 for b in budgets)
            or any(b<=a for a,b in zip(budgets,budgets[1:])) or grid.ndim!=1 or len(grid)<2 or np.any(np.diff(grid)<=0)):
        raise ValueError('complete explicit thermal basis budgets and increasing spectral grid required')
    limits={k:control[k] for k in ('maximum_states','maximum_bytes')}
    common={k:control[k] for k in ('sigma_cm','maximum_steps','checkpoint_steps','relative_l1_tolerance',
        'purification_steps','purification_check_steps','purification_tolerance','maximum_bytes')}
    identity=hashlib.sha256(json.dumps(request,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    cache=None if checkpoint_directory is None else Path(checkpoint_directory)/identity
    if cache is not None:cache.mkdir(parents=True,exist_ok=True)
    def displaced_converged(delta,dz,audit):
        return (displaced_version and delta is not None and dz is not None
            and delta<=control['basis_relative_l1_tolerance']
            and dz<=control['partition_relative_tolerance']
            and audit['relative_source_strength_omission']<=control['basis_relative_l1_tolerance'])
    prior=None;prior_z=None;records=[]
    for budget in budgets:
        if budget_selection is not None and budget not in budget_selection:continue
        suffix='' if not partial else '_channels_'+'_'.join(str(c) for c in selected)
        profile_path=None if cache is None else cache/f'budget_{budget}{suffix}.npz'
        record_path=None if cache is None else cache/f'budget_{budget}{suffix}.json'
        if profile_path is not None and profile_path.exists() and record_path.exists():
            saved=json.loads(record_path.read_text())
            if (saved['configuration_sha256']!=identity or saved['budget']!=budget
                    or saved['profile_sha256']!=hashlib.sha256(profile_path.read_bytes()).hexdigest()):
                raise ValueError('thermal checkpoint content or request differs')
            with np.load(profile_path,allow_pickle=False) as archive:
                if not np.array_equal(archive['grid_cm'],grid):raise ValueError('thermal checkpoint grid differs')
                profile=archive['profile'].copy()
            if profile.shape!=grid.shape or not np.isfinite(profile).all():raise ValueError('invalid thermal checkpoint profile')
            record=saved['record'];audit=record['thermal']
            delta=None if prior is None else float(np.trapezoid(abs(profile-prior),grid)/audit['source_strength_au2'])
            dz=None if prior_z is None else abs(audit['partition_ratio']/prior_z-1)
            record.update(relative_l1_basis_change=delta,relative_partition_change=dz)
            records.append(record);prior=profile;prior_z=audit['partition_ratio']
            if status_callback:status_callback(dict(status='REUSED_COMPLETED_BUDGET',budget=budget))
            if displaced_converged(delta,dz,audit):break
            continue
        if status_callback:status_callback(dict(status='ASSEMBLING_CORRELATED_OPERATORS',budget=budget))
        def report(value):
            if status_callback:status_callback(dict(status='SPECTRAL_QUADRATURE',budget=budget,**value))
        if displaced_version:
            from .state_displaced_oscillators import assemble_state_displaced_harmonic
            from .thermofield_lvc import gaussian_lanczos_profile
            if completed_version:
                from .optical_source_completion import assemble_source_completed_harmonic
                assembler=assemble_source_completed_harmonic
            else:assembler=assemble_state_displaced_harmonic
            final,sources,basis=assembler(request['initial'],request['final'],
                request['optical'],request['temperature_K'],weights,budget,limits)
            profile,quadrature=gaussian_lanczos_profile(final,np.zeros((final.ne,3)),grid,
                source_vectors=sources,reduce_components=False,status_callback=report,
                checkpoint_directory=None if cache is None else cache/f'budget_{budget}_parts',
                checkpoint_operator_sha256=hashlib.sha256((identity+f':{budget}').encode()).hexdigest(),
                **{k:common[k] for k in ('sigma_cm','maximum_steps','checkpoint_steps','relative_l1_tolerance')})
            audit=dict(partition_ratio=1.,source_strength_au2=basis['source_strength_au2'],
                relative_source_strength_omission=basis['relative_source_strength_omission'],
                purification=dict(exact_harmonic_Gibbs_vacuum=True),quadrature=quadrature,
                thermal_representation='state-displaced full thermofield oscillator space')
        else:
            prep,final,h0,mu,sam,basis=assemble_correlated_operators(request['initial'],request['final'],
                request['optical'],request['temperature_K'],weights,budget,limits,
                allow_local_unstable_final=allow_local)
            profile,audit=correlated_dvr_thermal_profile(final,prep,h0,mu,sam,grid,
                temperature_K=request['temperature_K'],status_callback=report,
                checkpoint_directory=None if cache is None else cache/f'budget_{budget}_parts',
                checkpoint_operator_sha256=hashlib.sha256((identity+f':{budget}').encode()).hexdigest(),
                channel_indices=selected if partial else None,**common)
        delta=None if prior is None else float(np.trapezoid(abs(profile-prior),grid)/audit['source_strength_au2'])
        dz=None if prior_z is None else abs(audit['partition_ratio']/prior_z-1)
        records.append(dict(budget=budget,basis=basis,thermal=audit,relative_l1_basis_change=delta,relative_partition_change=dz))
        prior=profile;prior_z=audit['partition_ratio']
        if cache is not None:
            temporary=profile_path.with_suffix('.tmp')
            with temporary.open('wb') as stream:np.savez_compressed(stream,grid_cm=grid,profile=profile)
            temporary.replace(profile_path)
            metadata=dict(configuration_sha256=identity,budget=budget,
                profile_sha256=hashlib.sha256(profile_path.read_bytes()).hexdigest(),record=records[-1])
            temporary=record_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(vibronic_json_value(metadata),indent=2,allow_nan=False)+'\n')
            temporary.replace(record_path)
        if status_callback:status_callback(dict(status='COMPLETED_BUDGET',budget=budget,
            relative_l1_basis_change=delta,relative_partition_change=dz))
        if displaced_converged(delta,dz,audit):break
    passed=(len(records)>1 and delta<=control['basis_relative_l1_tolerance'] and dz<=control['partition_relative_tolerance'])
    if displaced_version:passed=passed and displaced_converged(delta,dz,audit)
    identity=hashlib.sha256(json.dumps(request,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    result_schema='matrix.trinity.coupled_thermal_result.'+schema.rsplit('.',1)[1]
    return vibronic_json_value(dict(schema=result_schema,configuration_sha256=identity,
        status='partial_optical_channels_only' if partial else ('basis_quadrature_and_thermal_checks_passed' if passed else 'numerical_controls_pending'),
        **(dict(selected_optical_channels=list(selected),full_spectrum_qualified=False) if partial else {}),
        reference=reference,pes_model=request['pes_model'],temperature_K=request['temperature_K'],
        **(dict(final_curvature_policy=policy,
            minimum_final_SAM_curvatures_cm=[float(np.min(np.linalg.eigvalsh(np.asarray(a,float))))
                for a in request['final']['potential_cm']] if nm else [],
            global_excited_state_stability_asserted=False) if local_version else {}),
        convergence=records,
        wavenumbers_cm=grid,density_au2_per_cm=profile,photon_energy_factor_applied=False,
        scope=('prepared common-gauge VG/AH/VH FC/HT fields with optional DVR; full interacting initial thermal Hamiltonian'
            if vg_version else 'prepared common-gauge AH/VH FC/HT/DVR fields; full interacting initial thermal Hamiltonian')))


def run_thermal_channel_task(configuration,*,checkpoint_directory=None,status_callback=None):
    """KeyMaker task for independent channels of an unchanged full request.

    Task output is explicitly partial. The complete original fields bind all
    recurrence identities, so a finished channel can be reused by the original
    full owner. Work directories must be private or externally single-writer.
    """
    _keys(configuration,{'schema','configuration','execution'},'thermal channel task')
    if configuration['schema']!='matrix.trinity.thermal_channel_task.v1':
        raise ValueError('identified thermal channel task required')
    execution=configuration['execution'];_keys(execution,{'channels','budgets'},'channel execution')
    result=run_correlated_thermal_workflow(configuration['configuration'],
        checkpoint_directory=checkpoint_directory,status_callback=status_callback,
        channel_indices=execution['channels'],budget_selection=execution['budgets'])
    result['schema']='matrix.trinity.thermal_channel_task_result.v1'
    return result
