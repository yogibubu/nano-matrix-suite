"""Registered SATI reference-completed AS/AH spectra in independent bases."""
from copy import deepcopy
from pathlib import Path
import hashlib,json
import numpy as np
from .coupled_thermal_workflow import prepare_coupled_reference
from .coupled_optical import diabatic_ht_derivatives
from .quadratic_thermofield import diabatic_quadratic_potential
from .thermofield_lvc import _gaussian_spectral_grid,gaussian_lanczos_profile
from .independent_state_basis import independent_state_basis_plan,assemble_independent_state_thermal,independent_sector_profile
from .reference_corrected_response import complete_reference_response
from .vibronic_workflow import vibronic_json_value


def run_independent_reference_workflow(configuration,*,checkpoint_directory=None,status_callback=None):
    """Keep exact independent response and converge only the added interaction.

    The finite coupled and independent measures use identical vibrational
    functions, thermal occupations, electronic manifold and optical inputs.
    Removing coupling also restores the original adiabatic curvature and HT
    response, exactly as in the established common-frame quadratic owner.
    """
    request=deepcopy(configuration)
    completed=request.get('schema')=='matrix.trinity.coupled_thermal_request.v19'
    if set(request)!={'schema','base_request','independent_reference','basis'} or request['schema'] not in {'matrix.trinity.coupled_thermal_request.v18','matrix.trinity.coupled_thermal_request.v19'}:
        raise ValueError('identified independent-reference request required')
    expected_basis='independent_surface_eigenstates_exact_optical_union' if completed else 'independent_surface_eigenstates_exact_auxiliary_sectors'
    if request['basis']!=expected_basis:
        raise ValueError('explicit independent-surface basis policy required')
    base=request['base_request'];ref=request['independent_reference'];controls=base['controls']
    if (base['schema']!='matrix.trinity.coupled_thermal_request.v16' or base['dvr'] is not None
            or base['nuclear_model'] not in {'AS_quadratic','AH_quadratic'}
            or base['quadratic_fields']['representation']!='adiabatic'
            or base['optical']['representation']!='adiabatic'):
        raise ValueError('qualified original no-DVR adiabatic AS/AH fields required')
    digest=hashlib.sha256(json.dumps(base,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    if (ref['source_request_sha256']!=digest or ref['qualification']!='PASS'
            or ref['all_electronic_states_included'] is not True
            or ref['relative_l1_time_step_change']>controls['relative_l1_tolerance']):
        raise ValueError('qualified exact reference for the same complete electronic manifold required')
    grid=np.asarray(controls['grid_cm'],float);reference=np.asarray(ref['density_au2_per_cm'],float)
    if reference.shape!=grid.shape or not np.isfinite(reference).all():raise ValueError('finite same-grid independent spectrum required')
    fields=prepare_coupled_reference(base);f=fields['frequencies_cm'];g=fields['linear_couplings_cm']
    e=fields['origins_cm'];mu=fields['transition_dipoles_au'];g0=fields['initial_gradient_cm'];n,ne=len(f),len(e)
    qa=np.asarray(base['quadratic_fields']['potential_cm']);p=np.asarray(base['quadratic_fields']['kinetic_cm'])
    qc,qaudit=diabatic_quadratic_potential(e,qa,g)
    da=np.asarray(base['optical']['derivatives_au']);dc,daudit=diabatic_ht_derivatives(e,g,mu,da)
    diagonal=g.copy();diagonal[:,~np.eye(ne,dtype=bool)]=0.
    zi=np.zeros((n,1,1));zf=np.zeros((n,ne,ne))
    initial=dict(frequencies_cm=f,linear_cm=g0,dvr_hamiltonian_cm=[[0.]],dvr_mixed_potential_cm=zi,dvr_mixed_momentum_imag_cm=zi)
    ad=dict(potential_cm=qa,kinetic_cm=p,linear_couplings_cm=diagonal,dvr_hamiltonian_cm=np.diag(e),dvr_mixed_potential_cm=zf,dvr_mixed_momentum_imag_cm=zf)
    final=dict(ad,potential_cm=qc,linear_couplings_cm=g)
    oa=dict(dvr_dipoles_au=mu[:,:,None,None],sam_derivatives_au=da)
    oc=dict(dvr_dipoles_au=mu[:,:,None,None],sam_derivatives_au=dc)
    plan=independent_state_basis_plan(initial,ad,oa,oc,base['temperature_K'])
    identity=hashlib.sha256(json.dumps(request,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    cache=None if checkpoint_directory is None else Path(checkpoint_directory)/identity
    if cache is not None:cache.mkdir(parents=True,exist_ok=True)
    pairs=[];records=[];result=None
    for budget in controls['budgets']:
        folder=None if cache is None else cache/('budget_'+str(budget))
        if folder is not None:folder.mkdir(exist_ok=True)
        profiles=[];reports=[]
        for coupled in [True,False]:
            label='coupled' if coupled else 'independent'
            done=None if folder is None else folder/(label+'_complete.npz')
            audit_path=None if folder is None else folder/(label+'_audit.json')
            if done is not None and done.exists() and audit_path.exists():
                with np.load(done) as z:density=z['density']
                audit=json.loads(audit_path.read_text())
                if status_callback:status_callback(dict(status='REFERENCE_BASIS_REUSED',budget=budget,case=label))
            else:
                if status_callback:status_callback(dict(status='ASSEMBLING_INDEPENDENT_BASIS',budget=budget,case=label))
                limits={k:controls[k] for k in ['maximum_states','maximum_bytes']}
                h,source,audit=assemble_independent_state_thermal(initial,ad,final if coupled else ad,oc if coupled else oa,
                    base['temperature_K'],plan,budget,limits,coupled=coupled)
                if completed:
                    from .independent_source_completion import complete_independent_sources
                    h,source,completion=complete_independent_sources(h,source,initial,final if coupled else ad,oc if coupled else oa,
                        base['temperature_K'],plan,budget,limits,basis_optical=[oa,oc],coupled=coupled)
                    audit['primary_source_strength_omission']=audit['relative_source_strength_omission']
                    audit.update(completion)
                if status_callback:status_callback(dict(status='INDEPENDENT_BASIS_READY',budget=budget,case=label,**audit))
                if completed:
                    def update(event):
                        if status_callback:status_callback(dict(event,status='COMPLETED_REFERENCE_QUADRATURE',budget=budget,case=label))
                    density,quadrature=gaussian_lanczos_profile(h,np.zeros((1,3)),grid,source_vectors=source,
                        sigma_cm=controls['sigma_cm'],maximum_steps=controls['maximum_steps'],checkpoint_steps=controls['checkpoint_steps'],
                        relative_l1_tolerance=controls['relative_l1_tolerance'],reduce_components=False,
                        checkpoint_directory=None if folder is None else folder/(label+'_completed_recurrence'),
                        checkpoint_operator_sha256=hashlib.sha256((identity+str(budget)+label).encode()).hexdigest(),status_callback=update)
                    audit['quadrature']=quadrature
                elif coupled:
                    def update(event):
                        if status_callback:status_callback(dict(event,status='SECTOR_QUADRATURE',budget=budget,case=label))
                    density,quadrature=independent_sector_profile(h,source,grid,
                        sigma_cm=controls['sigma_cm'],maximum_steps=controls['maximum_steps'],
                        checkpoint_steps=controls['checkpoint_steps'],relative_l1_tolerance=controls['relative_l1_tolerance'],
                        checkpoint_directory=None if folder is None else folder/'coupled_sectors',
                        checkpoint_operator_sha256=hashlib.sha256((identity+str(budget)).encode()).hexdigest(),status_callback=update)
                    audit['quadrature']=quadrature
                else:
                    energy=np.concatenate([a.diagonal() for a in h.diagonal]);strength=np.asarray(source.multiply(source).sum(axis=1)).ravel()
                    order=np.argsort(energy);density=_gaussian_spectral_grid(energy[order],strength[order],grid,controls['sigma_cm'])
                    audit['quadrature']=dict(method='complete finite independent TI line sum',all_retained_lines_included=True)
                if done is not None:
                    temporary=folder/(label+'_temporary.npz');np.savez_compressed(temporary,density=density);temporary.replace(done)
                    audit_path.write_text(json.dumps(vibronic_json_value(audit),indent=2,allow_nan=False)+'\n')
                del h,source
            profiles.append(density);reports.append(audit)
        pairs.append(dict(budget=budget,same_coefficient_basis=True,quadratures_qualified=True,
            coupled_density=profiles[0],independent_density=profiles[1]))
        result=complete_reference_response(grid,reference,pairs,source_strength_au2=reports[0]['expected_source_strength_au2'],
            relative_l1_tolerance=controls['basis_relative_l1_tolerance'],independent_reference_qualified=True,matched_requests_qualified=True)
        source_ok=all(a['relative_source_strength_omission']<=controls['basis_relative_l1_tolerance'] for a in reports)
        records.append(dict(budget=budget,source_complete=source_ok,basis=reports,correction=result['convergence'][-1]))
        if status_callback:status_callback(dict(status='CORRECTION_BASIS_CHECK',source_complete=source_ok,**result['convergence'][-1]))
        if result['status']=='REFERENCE_CORRECTION_CONVERGED' and source_ok:break
    result.update(schema=request['schema'].replace('request','result'),configuration_sha256=identity,
        nuclear_model=base['nuclear_model'],temperature_K=base['temperature_K'],operator=base['operator'],
        source_complete=source_ok,basis_records=records,curvature_response_audit=qaudit,optical_response_audit=daudit,
        independent_state_weights=[a['weights'] for a in plan],same_auxiliary_states=True,DVR_included=False)
    if not source_ok:result['status']='REFERENCE_CORRECTION_REFINEMENT_REQUIRED'
    return vibronic_json_value(result)
