"""KEYMAKER native ESALC-I advanced tunneling request adapter."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np

from .advanced_tunneling import (
    build_sct_path, sct_transmission, sct_thermal_correction,
    miller_cumulative_probability, miller_hdc_thermal_flux,
    rates_from_cumulative_probability, transverse_hdc_energy_model, sct_hdc_cvt_rates,
)


def _native_field(raw):
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
    if not isinstance(raw,dict) or 'quartic_coverage' not in raw:
        raise ValueError('native ESALC-I field needs an explicit quartic coverage declaration')
    allowed={'harmonic_sonic','cubic_sonic','quartic_sonic','metric_sonic',
        'metric_first_sonic','metric_second_sonic','pseudopotential_cm','quartic_coverage',
        'symmetry_actions','symmetry_tolerance'}
    if set(raw)-allowed:
        raise ValueError('unknown native ESALC-I field entry')
    return SonicVPT2Input(**raw)


def run_advanced_tunneling_workflow(configuration):
    """No PES acquisition: consume owner-prepared fields and an explicit origin.

    Miller/HDC rates are labeled finite action/energy windows. SCT consumes a
    complete supplied monotone-sided barrier and its asymptotic endpoints.
    Registration/dispatch never converts a local Miller result to a global rate.
    """
    from matrix_trinity.transition_state import TransitionStateField, solve_transition_state_normal_form
    from matrix_trinity.vibronic_workflow import vibronic_json_value
    from matrix_gf.tunneling_path import internal_path_geometry
    request=deepcopy(configuration)
    if request.pop('schema',None)!='matrix.kinetics.advanced_tunneling_request.v1':
        raise ValueError('unsupported advanced tunneling request schema')
    allowed={'method','basis_id','saddle_field','electronic_barrier_cm','normal_form',
        'path','energies_cm','temperatures_K','classical_rates_s1','bath_states',
        'transmission','thermal_flux','rate_integration','transverse_sampling','coupled_operator_request'}
    if set(request)-allowed:
        raise ValueError('unknown advanced tunneling request entries')
    method=request['method']
    if method not in {'sct','zct','miller','miller_hdc_wang_landau','miller_hdc_enumeration'}:
        raise ValueError('unsupported advanced tunneling method')
    if 'coupled_operator_request' in request and method!='miller':
        raise ValueError('coupled-primary fallback belongs to the Miller owner route')
    basis=request['basis_id']
    if not isinstance(basis,str) or not basis.strip():
        raise ValueError('explicit ESALC-I coordinate identity required')
    native=_native_field(request['saddle_field'])
    field=TransitionStateField.from_trinity(native,
        barrier_energy_cm=request['electronic_barrier_cm'],basis_id=basis)
    if method in {'sct','zct'}:
        if set(request)&{'normal_form','bath_states','transmission','thermal_flux','rate_integration'}:
            raise ValueError('Miller controls cannot be applied to SCT/ZCT')
        p=request['path']
        if set(p)-{'arc_bohr_sqrt_amu','electronic_potential_cm','nodes',
                   'transverse_fields','hdc_controls','asymptotes_confirmed',
                   'transverse_mode_definition'}:
            raise ValueError('unknown SCT path entries')
        if p.get('asymptotes_confirmed') is not True:
            raise ValueError('SCT requires owner-confirmed physical adiabatic asymptotes')
        arc=np.asarray(p['arc_bohr_sqrt_amu'],float)
        nodes=p['nodes']
        if arc.ndim!=1 or len(arc)!=len(nodes) or np.count_nonzero(arc==0)!=1:
            raise ValueError('one node per arc point and one exact saddle at arc=0 required')
        index=int(np.flatnonzero(arc==0)[0])
        saddle=nodes[index]
        # Geometry and QNF consume the identical native F2/F3/G/G1 tensors.
        for name,reference in (('hessian_hartree',native.harmonic_sonic),
            ('metric_inverse_amu',native.metric_sonic),
            ('metric_first_inverse_amu',native.metric_first_sonic),
            ('cubic_hartree',native.cubic_sonic)):
            if not np.array_equal(np.asarray(saddle.get(name)),np.asarray(reference)):
                raise ValueError(f'SCT saddle and VPT2 field disagree: {name}')
        if np.any(np.asarray(saddle['gradient_hartree'])!=0):
            raise ValueError('exact stationary saddle derivatives required at arc=0')
        electronic=np.asarray(p['electronic_potential_cm'],float)
        if electronic.shape!=arc.shape or electronic[index]!=field.barrier_energy_cm:
            raise ValueError('SCT saddle electronic energy must share the declared barrier origin')
        mode_definition=p.get('transverse_mode_definition','curvilinear_surface')
        if any('transverse_mode_definition' in node for node in nodes):
            raise ValueError('transverse_mode_definition belongs to the path, not individual nodes')
        geometries=[internal_path_geometry(**node,transverse_mode_definition=mode_definition)
                    for node in nodes]
        zpe=None
        if 'transverse_fields' in p:
            from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
            if 'hdc_controls' in p and 'transverse_sampling' not in request:
                raise ValueError('anharmonic ZPE does not use HDC controls')
            from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
            if len(p['transverse_fields'])!=len(geometries):
                raise ValueError('one transverse field per path node required')
            zpe=[]
            for raw,geometry in zip(p['transverse_fields'],geometries):
                transverse=_native_field(raw)
                frequencies=_modalize_sonic_field(transverse)[0]
                if (frequencies.shape!=geometry.frequencies_cm.shape or not np.allclose(
                        np.sort(frequencies),np.sort(geometry.frequencies_cm),rtol=1e-7,atol=1e-6)):
                    raise ValueError('transverse field and ESALC-I path frequencies disagree')
                zpe.append(anharmonic_zero_point_energy(transverse)['zero_point_cm'])
        elif 'hdc_controls' in p:
            raise ValueError('HDC controls belong to excited-state sampling, not ZPE')
        path=build_sct_path(arc,electronic,geometries,transverse_zero_point_cm=zpe,basis_id=basis)
        result=dict(path=vars(path),geometry=[vars(g) for g in geometries])
        if 'transverse_sampling' in request:
            if 'transverse_fields' not in p or 'classical_rates_s1' in request:
                raise ValueError('SCT/CVT sampling requires transverse fields and computes its own classical rate')
            hdc_controls=p.get('hdc_controls',{})
            if set(hdc_controls)-{'alpha','beta_cm2'}:
                raise ValueError('unknown HDC excitation controls')
            models=[transverse_hdc_energy_model(_native_field(raw),basis_id=f'{basis}:{i}',**hdc_controls)
                    for i,raw in enumerate(p['transverse_fields'])]
            result['cvt_rates']=sct_hdc_cvt_rates(path,electronic,models,model=method,
                temperatures_K=request['temperatures_K'],**request['transverse_sampling'])
        if 'energies_cm' in request:
            result['probabilities']=sct_transmission(path,request['energies_cm'],model=method)
            result['energies_cm']=request['energies_cm']
        if 'temperatures_K' in request:
            result['thermal']=sct_thermal_correction(path,request['temperatures_K'],model=method,
                classical_rates_s1=request.get('classical_rates_s1'))
        elif 'classical_rates_s1' in request:
            raise ValueError('classical rates require temperatures')
        if not ({'temperatures_K','energies_cm'}&set(request)):
            raise ValueError('request a transmission grid or thermal correction')
    else:
        if set(request)&{'path','classical_rates_s1','temperatures_K','transverse_sampling'}:
            raise ValueError('Miller temperatures belong to thermal_flux/rate_integration')
        nf=solve_transition_state_normal_form(field,**request.get('normal_form',{}))
        if method=='miller':
            if 'thermal_flux' in request:
                raise ValueError('use an explicit HDC method for thermal_flux')
            if 'coupled_operator_request' in request:
                from .primary_channel_policy import plan_primary_channels
                from .coupled_workflow import run_coupled_operator_request
                plan=plan_primary_channels(nf,request['bath_states'],
                    action_interval=request.get('transmission',{}).get('action_interval',(-2.,2.)))
                if plan['requires_coupled_primary_surface']:
                    if 'rate_integration' in request:
                        raise ValueError('coupled operator request must own its statistical completion and rate integration')
                    coupled_path=Path(request['coupled_operator_request']).resolve()
                    coupled_configuration=json.loads(coupled_path.read_text())
                    if (coupled_configuration.get('parent_basis_id')!=basis or not set(plan['primary_modes']).issubset(
                            set(coupled_configuration.get('primary_modes',[])))):
                        raise ValueError('coupled source must share the molecular basis and include every promoted primary mode')
                    output=run_coupled_operator_request(coupled_path)
                    identity=hashlib.sha256(json.dumps(configuration,sort_keys=True,allow_nan=False).encode()).hexdigest()
                    return vibronic_json_value(dict(schema='matrix.kinetics.advanced_tunneling_result.v1',
                        method='coupled_primary_scattering',requested_method=method,basis_id=basis,
                        configuration_sha256=identity,normal_form_diagnostics=nf.diagnostics,
                        primary_channel_plan=plan,result=json.loads(output.read_text())))
            result=miller_cumulative_probability(nf,request['energies_cm'],request['bath_states'],
                                                 **request.get('transmission',{}))
            if 'rate_integration' in request:
                result['rates']=rates_from_cumulative_probability(request['energies_cm'],
                    result['cumulative_probability'],**request['rate_integration'])
        else:
            if set(request)&{'energies_cm','bath_states','transmission','rate_integration'}:
                raise ValueError('HDC occupation sampling uses thermal_flux controls')
            options=dict(request['thermal_flux'])
            if set(options)&{'method','normal_form'}:
                raise ValueError('thermal method comes from the KEYMAKER route')
            result=miller_hdc_thermal_flux(nf,
                method='wang_landau' if method.endswith('wang_landau') else 'enumeration',**options)
        result['normal_form_diagnostics']=nf.diagnostics
    identity=hashlib.sha256(json.dumps(configuration,sort_keys=True,allow_nan=False).encode()).hexdigest()
    return vibronic_json_value(dict(schema='matrix.kinetics.advanced_tunneling_result.v1',
        method=method,basis_id=basis,configuration_sha256=identity,result=result))


def run_advanced_tunneling_request(request_path):
    """Read one KEYMAKER request; all electronic/IRC acquisition is upstream."""
    path=Path(request_path).resolve();configuration=json.loads(path.read_text())
    if 'coupled_operator_request' in configuration:
        configuration['coupled_operator_request']=str((path.parent/configuration['coupled_operator_request']).resolve())
    return run_advanced_tunneling_workflow(configuration)
