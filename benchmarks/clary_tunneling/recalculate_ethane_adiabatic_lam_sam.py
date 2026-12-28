"""Periodic torsion/SAM relaxation from existing six IRC Hessians only.

The mixed quadratic Hessian defines a periodic linear SAM force. Its analytic
relaxation supplies a periodic potential correction and a positive path metric.
SAM stiffness is held fixed with angle; higher mixed LAM derivatives have not
been measured. No additional PES values, Hessians or angular scans are taken.
"""
import argparse,hashlib,json,socket
from dataclasses import replace
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import logsumexp
import qualify_ethane_local_torsion as local
import prepare_ethane_native_transfer as prep
import recalculate_ethane_local_torsion_rates as frozen
import recalculate_ethane_diagonal_lam_rates as workflow
from extend_polyatomic_campaign import chemical_chart
from freeze_reference_sctst_sct import compute_spectra
from matrix_smith import read_gic_definition_from_xyzin
from matrix_smith.local_torsion import build_local_torsion_section
from matrix_gf.local_lam import conditional_internal_modes
from matrix_trinity.periodic_sam_relaxation import build_periodic_sam_relaxation
from matrix_dvr.msr import periodic_rotor_levels_variable_inertia
from matrix_kinetics.rates import HC_OVER_KB_CM_K

ROOT=local.ROOT
OUT=ROOT/'docs/reports/ethane_adiabatic_lam_sam_20261027'


def local_force_packet(row,*,reactant=False):
    """Transform existing Cartesian derivatives, with their gradient term."""
    if reactant:
        xyz=np.array(json.loads((local.DATA/'reference_preparation.json').read_text())['reactant_embedded_xyz_A'])[:8]
        mass=prep.MASS[:8];definition=read_gic_definition_from_xyzin(local.DATA/'reactant.xyzin')
        source=local.OUT/'cartesian_reactant.npz';extra={}
        directory=local.OUT/'geometry/reactant'
    else:
        xyz=np.array(row['xyz_A']);mass=prep.MASS;definition=chemical_chart()
        arc=float(row['arc_A_sqrt_amu']);source=prep.FOLDER/f'cartesian_anchor_{arc:+.2f}.npz'
        if not source.exists():source=local.OUT/f'cartesian_{arc:+.2f}.npz'
        cov=np.array(row['tangent'])*np.repeat(np.sqrt(mass),3)
        extra=dict(fixed_cartesian_covectors=cov[None]);directory=local.OUT/'geometry'/f'node_{arc:+.2f}'
    if not source.exists():raise ValueError('missing acquired derivatives; no source acquisition permitted')
    data=np.load(source);g=data['gradient'];h=data['hessian']
    section=build_local_torsion_section(definition,xyz,mass,**extra)
    geometry=section.realization(directory);_,a,b=geometry(np.zeros(section.definition.rank))
    modes=conditional_internal_modes(g,h,a,b,mass,section.sam_indices)
    f=a.T@h@a+np.einsum('i,iab->ab',g,b)
    q=modes.coordinate_displacements.copy();cartesian=a@q
    norms=np.sqrt(np.sum(np.repeat(mass,3)[:,None]*cartesian**2,axis=0))
    q/=norms;cartesian/=norms
    if not np.allclose(cartesian.T@(np.repeat(mass,3)[:,None]*cartesian),np.eye(len(norms)),atol=1e-9):
        raise ValueError('mass-orthonormal conditional SAM coordinates required')
    rotor=section.torsion_indices[0]
    return dict(stiffness_cm=q.T@f@q*local.CM,mixed_force_cm=f[rotor]@q*local.CM,
        mixed_mass_metric=a[:,rotor]@(np.repeat(mass,3)[:,None]*cartesian),
        angular_curvature_cm_rad2=float(f[rotor,rotor])*local.CM,
        local_inertia_amu_A2=float(a[:,rotor]@(np.repeat(mass,3)*a[:,rotor])),
        frequencies_cm=modes.frequencies_cm,source_sha256=frozen.digest(source))


def fourier_values(coefficients,phi):
    value=np.full(len(phi),coefficients[0])
    for n in range(1,(len(coefficients)+1)//2):
        value+=coefficients[2*n-1]*np.cos(n*phi)+coefficients[2*n]*np.sin(n*phi)
    return value


def build(*,basis_size=121,all_sam=False,potential_only=False,angular_grid_size=4096):
    OUT.mkdir(parents=True,exist_ok=True)
    d,domain,summary=workflow.cached_inputs();d=dict(d)
    report=json.loads((workflow.ANCHORS/'five_anchor_results.json').read_text())
    source_rows={float(r['arc_A_sqrt_amu']):r for r in local.rows()}
    anchors=[]
    for p in report['points']:
        c=np.zeros(13);fit=p['fit'];c[0]=fit['constant_hartree']*local.CM
        for n,ca,si in zip(fit['harmonics'],fit['cosine_coefficients_hartree'],fit['sine_coefficients_hartree']):
            c[2*n-1]=ca*local.CM;c[2*n]=si*local.CM
        anchors.append((p['arc_A_sqrt_amu'],c,p['inertia_amu_A2']))
    ts=json.loads((frozen.OUT/'TS_torsion.json').read_text());archive=np.load(frozen.OUT/'TS_torsion.npz')
    c=np.array(ts['coefficients']);c[0]-=float(np.min(archive['generated_potential_cm']))
    anchors.append((0.,c,ts['moment_amu_A2']));anchors.sort(key=lambda r:r[0])
    controls=[];amplitudes=[]
    for arc,coeff,moment in anchors:
        cache=OUT/f'local_mixed_{arc:+.2f}.npz'
        if cache.exists():p=dict(np.load(cache))
        else:
            p=local_force_packet(source_rows[float(arc)]);np.savez_compressed(cache,**p)
        r=build_periodic_sam_relaxation(p['stiffness_cm'],p['mixed_force_cm'],periodicity=3,
            reference_inertia_amu_A2=moment,mixed_mass_metric=p['mixed_mass_metric'],
            energy_tolerance_cm=1e-10 if all_sam else 10.,
            relative_inertia_tolerance=1e-10 if all_sam else .01)
        if abs(float(p['local_inertia_amu_A2'])/moment-1)>1e-6:
            raise ValueError('physical rotor phase and archived DVR inertia differ')
        full=float(p['mixed_force_cm']@np.linalg.solve(p['stiffness_cm'],p['mixed_force_cm']))
        if float(p['angular_curvature_cm_rad2'])-full<=0:
            raise ValueError('relaxed torsional well is unstable; no sign repair')
        amplitudes.append([r.energy_amplitude_cm,r.inertia_amplitude_amu_A2,r.mixed_inertia_amu_A2])
        controls.append(dict(arc_A_sqrt_amu=arc,selected_SAM_count=len(r.selected_indices),
            selected_eigenmode_indices=r.selected_indices,
            selected_frequencies_cm=p['frequencies_cm'][list(r.selected_indices)],
            energy_amplitude_cm=r.energy_amplitude_cm,inertia_amplitude_amu_A2=r.inertia_amplitude_amu_A2,
            omitted_energy_bound_cm=r.omitted_energy_bound_cm,
            omitted_inertia_bound_amu_A2=r.omitted_inertia_bound_amu_A2+2*r.omitted_mixed_inertia_bound_amu_A2,
            full_harmonic_relaxation_curvature_cm_rad2=float(p['angular_curvature_cm_rad2'])-full,
            selected_harmonic_relaxation_curvature_cm_rad2=float(p['angular_curvature_cm_rad2'])-18*r.energy_amplitude_cm,
            source_sha256=str(p['source_sha256'])))
    positions=np.array([r[0] for r in anchors]);coeff=PchipInterpolator(positions,np.array([r[1] for r in anchors]),axis=0)
    logmoment=PchipInterpolator(positions,np.log([r[2] for r in anchors]))
    response=PchipInterpolator(positions,np.array(amplitudes),axis=0)
    arcs=d['path'].arc_bohr_sqrt_amu*.529177210903;phi=np.linspace(0,2*np.pi,angular_grid_size+1)
    spectra=[];moments=[]
    for arc in arcs:
        s=float(np.clip(arc,positions[0],positions[-1]));a,b,c=response(s)
        potential=fourier_values(coeff(s),phi)-a*np.sin(3*phi)**2
        inertia=np.full(len(phi),np.exp(logmoment(s)))
        if not potential_only:inertia+=b*np.cos(3*phi)**2-2*c*np.cos(3*phi)
        result=periodic_rotor_levels_variable_inertia(phi,potential,inertia,basis_size=basis_size)
        spectra.append(result['levels_cm']);moments.append(result['effective_moment_amu_A2'])
    levels=np.array(spectra);center=int(np.argmin(abs(arcs)));new_ts=float(levels[center,0])
    reactant_file=OUT/'local_mixed_reactant.npz'
    if reactant_file.exists():rp=dict(np.load(reactant_file))
    else:
        rp=local_force_packet(None,reactant=True);np.savez_compressed(reactant_file,**rp)
    rts=json.loads((frozen.OUT/'reactant_torsion.json').read_text());rarchive=np.load(frozen.OUT/'reactant_torsion.npz')
    rr=build_periodic_sam_relaxation(rp['stiffness_cm'],rp['mixed_force_cm'],periodicity=3,
        reference_inertia_amu_A2=rts['moment_amu_A2'],mixed_mass_metric=rp['mixed_mass_metric'],
        energy_tolerance_cm=1e-10 if all_sam else 10.,relative_inertia_tolerance=1e-10 if all_sam else .01)
    rc=np.array(rts['coefficients']);rc[0]-=float(np.min(rarchive['generated_potential_cm']))
    potential=fourier_values(rc,phi)+rr.potential_correction_cm(phi)
    inertia=np.full(len(phi),rts['moment_amu_A2'])
    if not potential_only:inertia+=rr.inertia_correction_amu_A2(phi)
    reactant_levels=periodic_rotor_levels_variable_inertia(phi,potential,inertia,basis_size=basis_size)['levels_cm']
    old_r=float(rarchive['levels_cm'][0]);delta_ts=new_ts-float(archive['levels_cm'][0]);delta_r=float(reactant_levels[0])-old_r
    beta=HC_OVER_KB_CM_K/d['T']
    delta_logq=logsumexp(-beta[:,None]*reactant_levels,axis=1)-logsumexp(-beta[:,None]*rarchive['levels_cm'],axis=1)
    d.update(A=d['A']+delta_ts,values=d['values']+delta_ts,
        path=replace(d['path'],adiabatic_potential_cm=d['path'].adiabatic_potential_cm+delta_ts),
        model=replace(d['model'],zero_point_cm=d['model'].zero_point_cm+delta_ts),
        R0=d['R0']+delta_r,origin=d['origin']+delta_r,logden=d['logden']+delta_logq,
        energies=d['energies']+delta_r)
    label=(('all_SAM' if all_sam else 'selected_SAM')+('_potential_only' if potential_only else '')
        +(f'_g{angular_grid_size}' if angular_grid_size!=4096 else ''))
    diagnostics=dict(model='periodic linear SAM force; analytic harmonic relaxation; one-dimensional variable-inertia DVR',
        anchors=controls,periodic_force='g_i sin(3 phi)/3; local mixed Hessian reproduced',
        path_interpolation='PCHIP Fourier coefficients, relaxation amplitudes and log physical inertia',
        boundary_model='constant nearest acquired model beyond [-0.50,+0.50]',
        energy_selection_tolerance_cm=1e-10 if all_sam else 10.,
        relative_inertia_selection_tolerance=1e-10 if all_sam else .01,
        metric_correction_included=not potential_only,reactant_selected_SAM_count=len(rr.selected_indices),
        TS_LAM_ground_cm=new_ts,reactant_LAM_ground_cm=float(reactant_levels[0]),
        TS_LAM_ground_change_cm=delta_ts,reactant_LAM_ground_change_cm=delta_r,
        effective_moments_amu_A2=moments,angular_grid_size=angular_grid_size,
        angular_fit_error_cm=max(p['independent_check_error_cm'] for p in report['points']),
        higher_mixed_LAM_SAM_derivatives_measured=False,
        approximation='SAM stiffness and SAM anharmonic constants held fixed with torsion; no frequency-modulation coupling',
        local_core='same SAM SCTST B/C; saddle LAM ground and every explicit torsional excitation updated',
        no_new_source_observations=True,source_plan_sha256=report['plan_sha256'])
    folder=OUT/label;folder.mkdir(exist_ok=True)
    frozen.save(folder/f'model_b{basis_size}_g{angular_grid_size}.json',diagnostics)
    np.savez_compressed(folder/f'path_levels_b{basis_size}_g{angular_grid_size}.npz',arcs=arcs,levels_cm=levels,
        reactant_levels_cm=reactant_levels,temperatures_K=d['T'])
    return d,domain,summary,arcs,levels,diagnostics,folder


def run(*,de=10.,subdivisions=4,basis_size=121,all_sam=False,potential_only=False,angular_grid_size=4096):
    if socket.gethostname() not in {'Mac.homenet.telecomitalia.it','oracle.sns.it'}:
        raise RuntimeError('verified Mac Studio or Oracle required')
    d,domain,summary,arcs,levels,diagnostics,folder=build(basis_size=basis_size,all_sam=all_sam,
        potential_only=potential_only,angular_grid_size=angular_grid_size)
    baseline=folder/f'baseline_b{basis_size}_g{angular_grid_size}.npz'
    fingerprint=hashlib.sha256(d['A'].tobytes()+d['values'].tobytes()+d['energies'].tobytes()
        +d['path'].effective_mass_ratio.tobytes()).hexdigest()
    if baseline.exists():
        if str(np.load(baseline)['fingerprint'])!=fingerprint:raise ValueError('stationary baseline checkpoint differs')
    else:
        E,table,_=compute_spectra(d)
        worker=folder/f'worker_b{basis_size}_g{angular_grid_size}';worker.mkdir(exist_ok=True)
        table[:,2]=frozen.wagner(d,E,table[:,1],output_directory=worker)
        np.savez_compressed(baseline,energies_cm=E,probabilities=table,fingerprint=fingerprint)
    d['baseline_spectra_path']=baseline
    workflow.cached_inputs=lambda:(d,domain,summary)
    workflow.prepare=lambda data,basis:(arcs,levels,diagnostics)
    workflow.OUT=folder
    workflow.run(de=de,subdivisions=subdivisions,basis_size=basis_size)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--de',type=float,default=10.)
    p.add_argument('--subdivisions',type=int,default=4);p.add_argument('--basis-size',type=int,default=121)
    p.add_argument('--all-sam',action='store_true');p.add_argument('--potential-only',action='store_true')
    p.add_argument('--angular-grid-size',type=int,default=4096)
    run(**vars(p.parse_args()))
