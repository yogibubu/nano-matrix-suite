"""TRINITY/SATI common-gauge FC/HT spectra with an optional owned DVR block."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np
from .coupled_thermal_workflow import prepare_coupled_reference, _keys
from .coupled_optical import diabatic_ht_derivatives, thermofield_optical_source_vectors
from .coupled_dvr_thermal import CoupledDVRThermalOperator, coupled_dvr_thermal_profile
from .thermofield_lvc import thermofield_parameters, weighted_thermofield_hamiltonian, gaussian_lanczos_profile
from .vibronic_workflow import vibronic_json_value

REQUEST_SCHEMA='matrix.trinity.coupled_thermal_request.v2'


def run_extended_thermal_workflow(configuration, *, checkpoint_directory=None, status_callback=None):
    request=deepcopy(configuration)
    displaced=request.get('schema')=='matrix.trinity.coupled_thermal_request.v17'
    minimum=displaced or request.get('schema')=='matrix.trinity.coupled_thermal_request.v16'
    quadratic=minimum or request.get('schema')=='matrix.trinity.coupled_thermal_request.v3'
    required={'schema','reference','operator','nuclear_model','frequencies_cm','origins_cm',
        'diagonal_gradients_cm','initial_gradient_cm','transition_dipoles_au','cas_energies_hartree',
        'coordinate_map_bohr','couplings','temperature_K','controls','optical','dvr','motion_partition'}
    if quadratic:required.add('quadratic_fields')
    if minimum:required.add('final_curvature_policy')
    if displaced:required.add('state_basis')
    _keys(request,required,'request')
    if (request['schema'] not in {REQUEST_SCHEMA,'matrix.trinity.coupled_thermal_request.v3','matrix.trinity.coupled_thermal_request.v16','matrix.trinity.coupled_thermal_request.v17'}
            or request['operator'] not in {'FC','FCHT'}):
        raise ValueError('identified v2 FC/FCHT request required')
    if displaced and request['state_basis']!={'type':'state_displaced','centre_rule':'initial_harmonic_force_balance','source_completion':'exact_optical_residuals'}:
        raise ValueError('identified state-displaced basis with exact optical completion required')
    has_dvr=request['dvr'] is not None
    if minimum and has_dvr:raise ValueError('minimum-to-minimum AS/AH v16 has no DVR block')
    if minimum and request['final_curvature_policy'] not in {'require_positive','retain_in_local_response'}:
        raise ValueError('explicit final-curvature policy required')
    local_response=minimum and request['final_curvature_policy']=='retain_in_local_response'
    expected='harmonic_LVC+DVR' if has_dvr else 'harmonic_LVC'
    if quadratic:
        model=request['quadratic_fields']['pes_model']
        allowed={'AS','AH'} if minimum else {'AH','VH'}
        if model not in allowed:raise ValueError('explicit supported quadratic model required')
        expected=model+'_quadratic'+('+DVR' if has_dvr else '')
    if request['nuclear_model']!=expected:raise ValueError('nuclear model does not match the supplied DVR block')
    fields=prepare_coupled_reference(request,allow_empty_bath=has_dvr)
    f=fields['frequencies_cm'];g=fields['linear_couplings_cm'];e=fields['origins_cm']
    mu=fields['transition_dipoles_au'];g0=fields['initial_gradient_cm'];nm,ne=len(f),len(e)
    curvature_audit=None
    if quadratic:
        from .quadratic_thermofield import diabatic_quadratic_potential
        quad=request['quadratic_fields']
        _keys(quad,{'pes_model','potential_cm','kinetic_cm','representation',
            'coordinate_basis_id','geometry_id','joint_transport_qualification'},'quadratic fields')
        if (any(quad[k]!=fields['reference'][k] for k in ('coordinate_basis_id','geometry_id'))
                or quad['joint_transport_qualification']!='PASS'):
            raise ValueError('quadratic potential, kinetic, optical and NAC fields require one qualified reference')
        q=np.asarray(quad['potential_cm'],float);p=np.asarray(quad['kinetic_cm'],float)
        if nm==0 and not q.size and not p.size:q=q.reshape(ne,0,0);p=p.reshape(ne,0,0)
        if (q.shape!=(ne,nm,nm) or p.shape!=q.shape
                or not all(np.isfinite(a).all() and np.allclose(a,a.swapaxes(1,2),atol=1e-10,rtol=0) for a in (q,p))
                or (nm and min(np.linalg.eigvalsh(p).ravel())<=0)):
            raise ValueError('complete symmetric quadratic fields and positive kinetic matrices required')
        if quad['representation']=='adiabatic':
            q,curvature_audit=diabatic_quadratic_potential(e,q,g)
        elif quad['representation']=='diabatic':
            curvature_audit=dict(convention='supplied common diabatic quadratic operator')
        else:raise ValueError('declare adiabatic or diabatic quadratic fields')
        if nm and not local_response and min(np.linalg.eigvalsh(q).ravel())<=0:
            raise ValueError('an unbounded SAM quadratic field must be promoted or supplied with its qualified anharmonic operator')
    partition=request['motion_partition']
    _keys(partition,{'all_quantum_modes','harmonic_bath_modes','dvr_modes'},'motion partition')
    all_modes=partition['all_quantum_modes'];sam=partition['harmonic_bath_modes'];lam=partition['dvr_modes']
    if (len(sam)!=nm or len(lam)!=(1 if has_dvr else 0) or len(set(all_modes))!=len(all_modes)
            or len(set(sam+lam))!=len(sam+lam) or set(all_modes)!=set(sam+lam)):
        raise ValueError('every quantum coordinate must occur exactly once in SAM or DVR')
    optical=request['optical']
    _keys(optical,{'derivatives_au','representation','joint_phase_qualification'},'optical input')
    derivative=np.asarray(optical['derivatives_au'],float)
    if not derivative.size and nm==0:derivative=derivative.reshape(0,ne,3)
    if (derivative.shape!=(nm,ne,3) or not np.isfinite(derivative).all()
            or optical['joint_phase_qualification']!='PASS'):
        raise ValueError('complete common-gauge FC/HT derivatives required')
    if request['operator']=='FC' and np.any(derivative!=0):
        raise ValueError('FC requests cannot silently include HT derivatives')
    if optical['representation']=='adiabatic':
        derivative,optical_audit=diabatic_ht_derivatives(e,g,mu,derivative)
        # FC is a constant operator in the specified diabatic model. It must
        # not acquire a derivative by converting a different adiabatic FC model.
        if request['operator']=='FC':
            raise ValueError('coupled FC requires a specified constant diabatic optical operator')
    elif optical['representation']=='diabatic':
        optical_audit=dict(convention='supplied common diabatic operator',retained_state_response_subtracted_by_producer=True)
    else:raise ValueError('declare adiabatic or diabatic optical representation')
    controls=request['controls']
    _keys(controls,{'grid_cm','sigma_cm','weights','budgets','maximum_states','maximum_bytes',
        'maximum_steps','checkpoint_steps','relative_l1_tolerance','basis_relative_l1_tolerance',
        'initial_dvr_levels','minimum_initial_probability'},'controls')
    budgets=controls['budgets'];weights=controls['weights'];grid=np.asarray(controls['grid_cm'],float)
    if (not isinstance(budgets,list) or not budgets or any(isinstance(b,bool) or not isinstance(b,int) or b<0 for b in budgets)
            or any(b<=a for a,b in zip(budgets,budgets[1:])) or len(weights)!=2*nm
            or any(isinstance(w,bool) or not isinstance(w,int) or w<1 for w in weights)
            or grid.ndim!=1 or len(grid)<2 or not np.isfinite(grid).all() or np.any(np.diff(grid)<=0)):
        raise ValueError('explicit complete occupation budgets, weights and increasing spectral grid required')
    for key in ('maximum_states','maximum_bytes','maximum_steps','checkpoint_steps'):
        if isinstance(controls[key],bool) or not isinstance(controls[key],int) or controls[key]<1:
            raise ValueError('positive explicit resource and iteration limits required')
    for key in ('sigma_cm','relative_l1_tolerance','basis_relative_l1_tolerance'):
        if not np.isfinite(controls[key]) or controls[key]<=0:raise ValueError('positive linewidth and convergence criteria required')
    if not 0<controls['minimum_initial_probability']<=1:
        raise ValueError('explicit retained thermal probability target required')
    ref=fields['reference']
    if has_dvr:
        dvr=request['dvr']
        dvr_keys={'coordinate_basis_id','geometry_id','electronic_gauge_id','coefficient_basis_id',
            'initial_hamiltonian_cm','final_hamiltonian_cm','dipole_operators_au','electronic_origins_included',
            'initial_reference_model','source_fit_sha256','qualification'}
        if quadratic:dvr_keys.add('sam_mixed_terms')
        _keys(dvr,dvr_keys,'DVR input')
        if any(dvr[k]!=ref[k] for k in ('coordinate_basis_id','geometry_id','electronic_gauge_id')):
            raise ValueError('DVR and electronic/nuclear reference frames differ')
        if (not dvr['coefficient_basis_id'] or dvr['electronic_origins_included'] is not True
                or dvr['initial_reference_model']!='shared_S0_path_frozen_SAM'
                or len(dvr['source_fit_sha256'])!=64
                or dvr['qualification']!={'fit':'PASS','kinetic':'PASS','basis':'PASS','domain':'PASS','operator_partition':'PASS'}):
            raise ValueError('qualified owned DVR fit, metric, basis, domain and single-counted partition required')
    origins=np.zeros((ne,ne)) if has_dvr else np.diag(e)
    ft,et,gt,occupations=thermofield_parameters(f,origins,g,g0,request['temperature_K'])
    previous=None;convergence=[];normalization=None;initial_ok=True;source_complete=True
    identity=hashlib.sha256(json.dumps(request,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    cache=None if checkpoint_directory is None else Path(checkpoint_directory)/identity
    if cache is not None:cache.mkdir(parents=True,exist_ok=True)
    for budget in budgets:
        if status_callback:status_callback(dict(status='ASSEMBLING_QUADRATIC_BASIS',budget=budget))
        common=dict(sigma_cm=controls['sigma_cm'],maximum_steps=controls['maximum_steps'],
                    checkpoint_steps=controls['checkpoint_steps'],relative_l1_tolerance=controls['relative_l1_tolerance'])
        extra={}
        if cache is not None:
            extra.update(checkpoint_directory=cache/('budget_'+str(budget)),
                checkpoint_operator_sha256=hashlib.sha256((identity+':'+str(budget)).encode()).hexdigest(),reduce_components=False)
        if status_callback:
            extra['status_callback']=lambda event:status_callback(dict(event,budget=budget,status='SPECTRAL_QUADRATURE'))
        if displaced:
            from .optical_source_completion import assemble_source_completed_harmonic
            zero_i=np.zeros((nm,1,1));zero_f=np.zeros((nm,ne,ne))
            initial_packet=dict(frequencies_cm=f,linear_cm=g0,dvr_hamiltonian_cm=[[0.]],
                dvr_mixed_potential_cm=zero_i,dvr_mixed_momentum_imag_cm=zero_i)
            final_packet=dict(potential_cm=q,kinetic_cm=p,linear_couplings_cm=g,
                dvr_hamiltonian_cm=np.diag(e),dvr_mixed_potential_cm=zero_f,dvr_mixed_momentum_imag_cm=zero_f)
            optical_packet=dict(dvr_dipoles_au=mu[:,:,None,None],sam_derivatives_au=derivative)
            bath,sources,basis=assemble_source_completed_harmonic(initial_packet,final_packet,optical_packet,
                request['temperature_K'],weights,budget,
                dict(maximum_states=controls['maximum_states'],maximum_bytes=controls['maximum_bytes']))
            # This LinearOperator already contains every electronic block.
            # Its scalar identity factor represents no physical DVR coordinate.
            extra['reduce_components']=False
            density,quadrature=gaussian_lanczos_profile(bath,np.zeros((1,3)),grid,source_vectors=sources,**extra,**common)
            missing=np.maximum(0.,np.asarray(basis['expected_strength_by_polarization_au2'])-np.asarray(sources.multiply(sources).sum(axis=0)).ravel())
            audit=dict(quadrature=quadrature,optical_source_completion=basis,
                omitted_source_strength_by_polarization_au2=missing)
            source_complete=basis['relative_source_strength_omission']<=controls['basis_relative_l1_tolerance']
            norm=float(sources.multiply(sources).sum())
        else:
            if quadratic:
                from .quadratic_thermofield import weighted_quadratic_thermofield_hamiltonian
                bath,basis,occupations=weighted_quadratic_thermofield_hamiltonian(f,origins,g,q,p,g0,
                    request['temperature_K'],weights,budget,
                    maximum_states=controls['maximum_states'],maximum_bytes=controls['maximum_bytes'])
            else:
                bath,basis=weighted_thermofield_hamiltonian(ft,et,gt,weights,budget,
                    maximum_states=controls['maximum_states'],maximum_bytes=controls['maximum_bytes'])
            common=dict(sigma_cm=controls['sigma_cm'],maximum_steps=controls['maximum_steps'],
                        checkpoint_steps=controls['checkpoint_steps'],relative_l1_tolerance=controls['relative_l1_tolerance'])
            if has_dvr:
                final_dvr=dvr['final_hamiltonian_cm'];mixed=[]
                if quadratic:
                    final_dvr,mixed=_mixed_dvr_operators(dvr['sam_mixed_terms'],final_dvr,
                        f,g0,occupations,weights,budget,controls,electronic_count=ne)
                operator=CoupledDVRThermalOperator(bath,final_dvr,ne,
                    maximum_states=controls['maximum_states'],maximum_bytes=controls['maximum_bytes'],mixed_terms=mixed)
                density,audit=coupled_dvr_thermal_profile(operator,dvr['initial_hamiltonian_cm'],
                    dvr['dipole_operators_au'],derivative,f,g0,occupations,weights,budget,grid,
                    temperature_K=request['temperature_K'],initial_state_count=controls['initial_dvr_levels'],**common)
                initial_ok=(audit['all_initial_levels_retained'] or
                    audit['retained_initial_probability']>=controls['minimum_initial_probability'])
                norm=audit['source_strength_au2'];del operator
            else:
                if controls['initial_dvr_levels']!=0:raise ValueError('no DVR levels are selected in a harmonic model')
                sources,audit=thermofield_optical_source_vectors(mu,derivative,f,g0,occupations,weights,budget,basis['nuclear_states'])
                extra={}
                if cache is not None:
                    extra.update(checkpoint_directory=cache/('budget_'+str(budget)),
                        checkpoint_operator_sha256=hashlib.sha256((identity+':'+str(budget)).encode()).hexdigest(),reduce_components=False)
                if status_callback:
                    extra['status_callback']=lambda event:status_callback(dict(event,budget=budget,status='SPECTRAL_QUADRATURE'))
                density,quadrature=gaussian_lanczos_profile(bath,mu,grid,source_vectors=sources,**extra,**common)
                audit['quadrature']=quadrature
                norm=float(sources.multiply(sources).sum())
        if norm<=0:raise ValueError('nonzero optical source required')
        if quadratic and not displaced:
            optical_records=[s['optical_source_audit'] for s in audit['sectors']] if has_dvr else [audit]
            source_complete=all(not np.any(np.asarray(a['omitted_source_strength_by_polarization_au2'])!=0)
                for a in optical_records)
        if normalization is None:normalization=norm
        delta=None if previous is None else float(np.trapezoid(abs(density-previous),grid)/normalization)
        convergence.append(dict(basis=basis,source_and_thermal_audit=audit,relative_l1_basis_change=delta))
        previous=density;del bath
        if status_callback:status_callback(dict(status='BASIS_CHECK',budget=budget,relative_l1_basis_change=delta,source_complete=source_complete))
        if minimum and delta is not None and delta<=controls['basis_relative_l1_tolerance'] and initial_ok and source_complete:break
    converged=len(budgets)>1 and delta<=controls['basis_relative_l1_tolerance'] and initial_ok and source_complete
    identity=hashlib.sha256(json.dumps(request,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    return vibronic_json_value(dict(schema=request['schema'].replace('request','result'),configuration_sha256=identity,
        status='basis_quadrature_and_thermal_checks_passed' if converged else 'numerical_controls_pending',
        reference=ref,motion_partition=partition,operator=request['operator'],nuclear_model=expected,
        optical_gauge_audit=optical_audit,quadratic_curvature_audit=curvature_audit,coupling_conversion=fields['coupling_reports'],
        linear_couplings_cm=g,convergence=convergence,temperature_K=request['temperature_K'],
        complete_FC_HT_source_retained=source_complete,
        wavenumbers_cm=grid,density_au2_per_cm=density,photon_energy_factor_applied=False,
        scope=('common-frame AS/AH quadratic FC/HT thermal response without DVR; no electronic acquisition' if minimum else 'prepared common-gauge operators; DVR uses its declared shared-S0-path/frozen-SAM model; no electronic acquisition')))


def _mixed_dvr_operators(packet,final_dvr,frequencies,initial_gradient,occupation,weights,budget,controls,*,electronic_count=1):
    """Retain complete supplied mixed potential/momentum tensors as factors."""
    from .quadratic_thermofield import weighted_linear_thermal_operator
    _keys(packet,{'potential_cm','momentum_imag_cm','initial_potential_cross_cm',
        'initial_momentum_imag_cross_cm'},'mixed SAM/DVR fields')
    final=np.array(final_dvr,float,copy=True);nm=len(frequencies);na=len(final)
    if electronic_count<1 or na%electronic_count:
        raise ValueError('mixed DVR fields require complete electronic coefficient blocks')
    nl=na//electronic_count
    q=np.asarray(packet['potential_cm'],float);p=np.asarray(packet['momentum_imag_cm'],float)
    if not q.size and nm==0:q=q.reshape(0,na,na);p=p.reshape(0,na,na)
    if (q.shape!=(nm,na,na) or p.shape!=q.shape
            or not all(np.isfinite(a).all() for a in (q,p))
            or not np.allclose(q,q.swapaxes(1,2),atol=1e-10,rtol=0)
            or not np.allclose(p,-p.swapaxes(1,2),atol=1e-10,rtol=0)):
        raise ValueError('complete mixed coordinate and imaginary momentum matrices required')
    for key in ('initial_potential_cross_cm','initial_momentum_imag_cross_cm'):
        a=np.asarray(packet[key],float)
        if nm==0 and not a.size:a=a.reshape(0,nl,nl)
        if a.shape!=(nm,nl,nl) or not np.isfinite(a).all() or np.any(a!=0):
            raise ValueError('the declared factorized initial DVR/SAM trace requires explicitly zero initial cross operators')
    final-=np.einsum('k,kij->ij',initial_gradient/frequencies,q)
    terms=[]
    for k in range(nm):
        for field,momentum in ((q[k],False),(p[k],True)):
            if not np.any(field):continue
            coefficients=np.zeros(2*nm)
            coefficients[k]=np.sqrt(occupation[k]+1)
            coefficients[nm+k]=(-1 if momentum else 1)*np.sqrt(occupation[k])
            bath,_=weighted_linear_thermal_operator(coefficients,weights,budget,momentum=momentum,
                maximum_states=controls['maximum_states'],maximum_bytes=controls['maximum_bytes'])
            terms.append((-field if momentum else field,bath))
    return final,terms
