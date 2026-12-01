"""Reusable qualification and statistical completion of coupled channel flux.

Numerical operator convergence, statistical independence, and molecular model
accuracy are separate gates. The workflow never acquires electronic points,
changes a fit, clips a local saddle slope, or deletes a supplied channel.
"""
import numpy as np
from scipy.integrate import trapezoid
from .coupled_channels import coupled_channel_transmission,coupled_block_transmission
from .rates import HC_OVER_KB_CM_K


def qualify_coupled_surface(surface, *, domain, spatial_steps, energies_cm,
        temperatures_K, basis_sizes=None, domain_expansion=2., relative_tolerance=.01,
        maximum_grid_points=20001, kinetic_coefficient_cm=None,maximum_operator_bytes=512*1024**2):
    """Independent grid, box, energy quadrature and nested-basis controls.

    ``surface.evaluate(s)`` must return a fixed-basis Hermitian Hamiltonian,
    including the transverse kinetic operator once. ``surface`` must retain
    its exact endpoint matrices. All generated sites evaluate this function.
    Primary-basis convergence is tested only within the supplied nested family;
    it cannot certify absent modes or an unsupplied infinite basis.
    """
    d=np.asarray(domain,float);steps=np.asarray(spatial_steps,float)
    energy=np.asarray(energies_cm,float);T=np.asarray(temperatures_K,float)
    if (d.shape!=(2,) or not np.all(np.isfinite(d)) or d[0]>=d[1]
            or steps.ndim!=1 or len(steps)<2 or not np.all(np.isfinite(steps)) or np.any(steps<=0)
            or np.any(np.diff(steps)>=0) or energy.ndim!=1 or len(energy)<5
            or not np.all(np.isfinite(energy)) or np.any(np.diff(energy)<=0)
            or not np.allclose(np.diff(energy),energy[1]-energy[0],rtol=1e-9,atol=1e-10)
            or T.ndim!=1 or not len(T) or np.any(T<=0) or not np.all(np.isfinite(T))
            or not np.isfinite(domain_expansion) or domain_expansion<=0
            or not np.isfinite(relative_tolerance) or relative_tolerance<=0):
        raise ValueError('finite ordered domain, decreasing steps, uniform energies and positive controls required')
    channels=len(surface.left_matrix_cm)
    sizes=[channels] if basis_sizes is None else list(basis_sizes)
    if (not sizes or any(isinstance(n,bool) or not isinstance(n,int) or not 1<=n<=channels for n in sizes)
            or any(a>=b for a,b in zip(sizes,sizes[1:])) or sizes[-1]!=channels):
        raise ValueError('increasing nested basis sizes ending in the full supplied basis required')
    beta=HC_OVER_KB_CM_K/T
    def thermal(E,N):
        return trapezoid(N[:,None]*np.exp(-(E-E[0])[:,None]*beta),x=E,axis=0)
    def propagate(bounds,step,count):
        points=int(np.ceil((bounds[1]-bounds[0])/step))+1
        if points>maximum_grid_points:raise MemoryError('declared coupled grid budget exceeded')
        if 6*points*channels**2*16>maximum_operator_bytes:
            raise MemoryError('coupled spatial operator exceeds the declared memory budget')
        x=np.linspace(*bounds,points)
        if hasattr(surface,'operator_on_grid'):
            if kinetic_coefficient_cm is not None:raise ValueError('native metric already supplies kinetic coefficients')
            operator=surface.operator_on_grid(x)
            for key in ['onsite_cm','hopping_cm']:operator[key]=operator[key][:,:count,:count]
            for key in ['left_threshold_matrix_cm','right_threshold_matrix_cm']:operator[key]=operator[key][:count,:count]
            result=coupled_block_transmission(energies_cm=energy,**operator)
        else:
            v=surface.evaluate(x)[:,:count,:count]
            result=coupled_channel_transmission(x,v,energy,kinetic_coefficient_cm=kinetic_coefficient_cm)
        return dict(domain=list(bounds),requested_step=float(step),actual_step=float(x[1]-x[0]),
            basis_size=count,grid_points=points,maximum_flux_error=result['maximum_flux_error'],
            scaled_thermal_integrals_cm=thermal(energy,result['cumulative_reaction_probability']),
            cumulative_reaction_probability=result['cumulative_reaction_probability'])
    rows=[propagate(d,step,channels) for step in steps]
    extended=[float(d[0]-domain_expansion),float(d[1]+domain_expansion)]
    final=propagate(extended,steps[-1],channels)
    if np.any(final['scaled_thermal_integrals_cm']<=0):raise ValueError('no finite positive thermal flux in the declared window')
    base=final['scaled_thermal_integrals_cm']
    controls=dict(spatial_step=rows[-1]['scaled_thermal_integrals_cm']/rows[-2]['scaled_thermal_integrals_cm']-1,
        domain=base/rows[-1]['scaled_thermal_integrals_cm']-1)
    indices=np.unique(np.r_[np.arange(0,len(energy),2),len(energy)-1])
    coarse=thermal(energy[indices],final['cumulative_reaction_probability'][indices])
    controls['energy_quadrature']=base/coarse-1
    basis_rows=[propagate(extended,steps[-1],n) for n in sizes[:-1]]
    if basis_rows:controls['nested_basis']=base/basis_rows[-1]['scaled_thermal_integrals_cm']-1
    # Rigorous upper bound on the unsampled high-energy integral of THIS
    # finite-channel model: 0 <= N(E) <= channel count. Not an infinite-bath bound.
    high_bound=channels*np.exp(-beta*(energy[-1]-energy[0]))/beta/base
    threshold=max(float(np.linalg.eigvalsh(surface.left_matrix_cm)[0]),
                  float(np.linalg.eigvalsh(surface.right_matrix_cm)[0]))
    lower_covered=bool(energy[0]<=threshold+1e-9)
    numerical=lower_covered and all(np.max(abs(v))<=relative_tolerance for v in controls.values()) and max(high_bound)<=relative_tolerance
    return dict(schema='matrix.kinetics.coupled_operator_qualification.v1',
        temperatures_K=T,energies_cm=energy,controls=controls,relative_tolerance=relative_tolerance,
        high_energy_relative_unitarity_bound=high_bound,lower_open_threshold_covered=lower_covered,
        spatial_runs=rows,extended_domain_run=final,nested_basis_runs=basis_rows,
        numerical_operator_qualified=bool(numerical),
        basis_convergence_tested=len(sizes)>1,
        physical_infinite_basis_completeness_qualified=False,
        molecular_rate_qualified=False,new_electronic_calls=0,
        grid_source='supplied_frozen_analytic_matrix_function_only')


def convolve_coupled_sectors(energies_cm,cumulative_probability,*,included_mode_ids,
                             sectors):
    """Shared positive SAM/LAM/rotation convolution, with an explicit ledger.

    Each sector supplies discrete excitation energies and state-count weights
    (a frozen WL measure is supported). Separability must be independently
    certified. A nonseparable mode belongs in the coupled Hamiltonian instead.
    Zero-point origins are added to the energy axis once, not to occupations.
    """
    from matrix_rovib.statistical_convolution import convolve_discrete_measure
    energy=np.asarray(energies_cm,float);values=np.asarray(cumulative_probability,float)
    if (energy.ndim!=1 or len(energy)<3 or values.shape!=energy.shape
            or not np.all(np.isfinite(energy)) or not np.all(np.isfinite(values)) or np.any(values<0)
            or energy[1]<=energy[0] or not np.allclose(np.diff(energy),energy[1]-energy[0])):
        raise ValueError('uniform finite energy grid and nonnegative cumulative probability required')
    included=list(included_mode_ids)
    if len(set(included))!=len(included):raise ValueError('duplicate primary mode identity')
    names=[];origin=0.;ledger=[]
    for sector in sectors:
        name=sector['name'];modes=list(sector['mode_ids'])
        if (not name or name in names or len(set(modes))!=len(modes) or set(modes)&set(included)):
            raise ValueError('statistical sector/mode double counting forbidden')
        if sector.get('independence_certified') is not True:
            raise ValueError('nonseparable sector must enter the coupled primary operator')
        zero=float(sector['zero_point_cm'])
        if not np.isfinite(zero):raise ValueError('finite explicit sector zero point required')
        values=convolve_discrete_measure(values,energy[1]-energy[0],sector['excitation_energies_cm'],
            sector['state_count_weights'],algorithm='positive_direct')[:len(energy)]
        origin+=zero;included+=modes;names.append(name)
        ledger.append(dict(name=name,mode_ids=modes,zero_point_cm=zero,
            independence_certified=True,convolution='matrix_rovib.positive_direct'))
    return dict(energies_cm=energy+origin,cumulative_reaction_probability=values,
        included_mode_ids=included,statistical_ledger=ledger,zero_point_added_cm=origin,
        high_energy_window_extended=False,full_molecular_completeness_qualified=False)


def run_coupled_operator_request(request_path):
    """Single reusable owner request referencing an existing KeyMaker fit.

    The fit/report/artifact fingerprints are checked before propagation. This
    internal owner API does not register a new user-facing KeyMaker menu route.
    """
    import json,hashlib
    from pathlib import Path
    from matrix_dvr.analytic_surface import POLICY_SHA256
    from matrix_dvr.asymptotic_surface import AsymptoticBarrierSurface
    from matrix_dvr.asymptotic_channels import AsymptoticChannelSurface
    from .advanced_tunneling import rates_from_cumulative_probability
    from matrix_trinity.vibronic_workflow import vibronic_json_value
    path=Path(request_path).resolve();raw=path.read_bytes();r=json.loads(raw)
    if (r.get('schema')!='matrix.kinetics.coupled_operator_request.v1'
            or not r.get('state_identity') or not r.get('transverse_basis_id') or not r.get('energy_origin')):
        raise ValueError('typed coupled operator request with state, fixed basis and energy origin required')
    report_path=(path.parent/r['analytic_fit_report']).resolve();fit=json.loads(report_path.read_text())
    if (fit.get('family')!='asymptotic_channel_matrix' or fit.get('status')!='fit_validated'
            or fit.get('policy_sha256')!=POLICY_SHA256 or fit.get('state_identity')!=r['state_identity']
            or fit.get('transverse_basis_id')!=r['transverse_basis_id']
            or fit.get('coordinate_units')!='bohr_sqrt_amu'
            or fit.get('basis_representation')!='fixed_transverse_wavefunctions'
            or fit.get('transverse_kinetic_included') is not True):
        raise ValueError('validated same-state fixed-basis KeyMaker channel fit required')
    artifact=Path(fit['artifact'])
    if hashlib.sha256(artifact.read_bytes()).hexdigest()!=fit['artifact_sha256']:
        raise ValueError('analytic channel artifact fingerprint differs')
    with np.load(artifact,allow_pickle=False) as data:
        coeff=data['coefficients_cm']
        chart=AsymptoticBarrierSurface(np.zeros(len(coeff)),float(data['center']),float(data['inverse_length']),
            0.,1.,tuple(data['sampled_domain']),float(data['asymmetry']))
        surface=AsymptoticChannelSurface(chart,coeff,data['left_matrix_cm'],data['right_matrix_cm'],str(data['basis_id']))
    qualification=qualify_coupled_surface(surface,**r['numerical_controls'])
    if not qualification['numerical_operator_qualified']:
        raise ValueError('coupled operator fails numerical qualification; no rate emitted')
    energy=qualification['energies_cm'];N=qualification['extended_domain_run']['cumulative_reaction_probability']
    result=dict(schema='matrix.kinetics.coupled_operator_result.v1',state_identity=r['state_identity'],
        transverse_basis_id=r['transverse_basis_id'],energy_origin=r['energy_origin'],
        request_sha256=hashlib.sha256(raw).hexdigest(),
        analytic_fit_report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
        analytic_artifact_sha256=fit['artifact_sha256'],qualification=qualification,
        molecular_rate_qualified=False,statistical_components_added=False)
    if 'statistical_completion' in r:
        stats=r['statistical_completion']
        completed=convolve_coupled_sectors(energy,N,included_mode_ids=stats['primary_mode_ids'],sectors=stats['sectors'])
        required=set(stats['required_mode_ids'])
        if required!=set(completed['included_mode_ids']):
            raise ValueError('statistical mode ledger is incomplete or contains unexpected modes')
        rates=rates_from_cumulative_probability(completed['energies_cm'],completed['cumulative_reaction_probability'],
            temperatures_K=qualification['temperatures_K'],log_reactant_partition=stats['log_reactant_partition'],
            path_degeneracy=stats['path_degeneracy'])
        result.update(statistical_components_added=True,statistical_completion=completed,finite_model_rates=rates)
    target=(path.parent/r.get('output_file','coupled_operator_result.json')).resolve()
    target.write_text(json.dumps(vibronic_json_value(result),indent=2,allow_nan=False)+'\n')
    return target
