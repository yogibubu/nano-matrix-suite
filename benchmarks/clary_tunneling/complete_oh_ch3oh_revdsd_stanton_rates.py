"""Assemble the finite, acquired revDSD SCTST/SCT model with Stanton energy.

Two curvature realizations and numerical resolutions are retained in the
result, rather than suppressing the rates behind a geometric audit gate.
No electronic or angular point acquisition is available in this driver.
"""
from pathlib import Path
from dataclasses import replace
import argparse
import json
import pickle
import socket
import sys
import shutil


def prepare(job):
    from oh_ch3oh_periodic_geometry import configure_dvr
    configure_dvr(job)
    for p in sorted((job/'rate_owner/packages').glob('*/src')):
        sys.path.insert(0, str(p))
    import numpy as np
    from scipy.interpolate import UnivariateSpline
    from scipy.optimize import linear_sum_assignment
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_smith.native_displacement import NativeInternalDisplacement
    from matrix_trinity.occupation_transport import orthogonal_mode_transport, transport_quadratic_occupation_model
    from matrix_trinity.hdc_polynomial import transition_state_hdc_polynomial_energy
    from matrix_trinity.ground_state_energy import saddle_channel_ground_energy
    from matrix_dvr.anchored_periodic_eg import AnchoredPeriodicEG
    from matrix_dvr.rational_periodic_eg import RationalPeriodicEG
    from matrix_dvr.msr import periodic_rotor_levels_variable_inertia
    from acquire_oh_ch3oh_reduced_periodic import zero_j_moment
    from acquire_oh_ch3oh_internal_fields import save, digest
    from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
    from oh_ch3oh_barrier_reference import barrier_reference
    cm = 219474.6313705; bohr = .529177210903
    base = job/'electronic_reference/revDSD_jun_cc_pVTZ/R1_TS_1'
    fields = job/'output/revdsd_CH_path/same_level_HPC_native_endpoint_interpolation'
    root = job/'output/CH_revdsd_Stanton_continuation_v2'; root.mkdir(exist_ok=True)
    packet = root/'prepared.pickle'
    if packet.exists():
        return pickle.loads(packet.read_bytes())
    nf = pickle.loads((base/'native_anharmonic_field/normal_form.pickle').read_bytes())
    source = np.load(base/'native_anharmonic_field/field.npz')
    mass = source['masses']; weights = np.repeat(mass, 3)
    reference = np.load(job/'output/revdsd_CH_path/mode_frame.npz')
    model0 = transition_state_hdc_polynomial_energy(nf, 0.)
    nf0 = saddle_channel_ground_energy(nf, 0.)-float(source['electronic_hartree'])*cm
    model0 = replace(model0, zero_point_cm=nf0)
    definition = read_gic_definition_from_xyzin(base/'LINK_frozen_seed.xyzin')
    primitives = {p.identifier: p for p in definition.primitives}
    phase_ids = []
    for axis in ({1, 2}, {3, 7}):
        ids = [i for i, c in enumerate(definition.gics)
            if len(c.coefficients or ((c.primitive_id, 1.),)) == 1
            and primitives[(c.coefficients or ((c.primitive_id, 1.),))[0][0]].function == 'D'
            and set(primitives[(c.coefficients or ((c.primitive_id, 1.),))[0][0]].atoms[1:3]) == axis]
        if len(ids) != 1: raise ValueError('unique exact geometric phases required')
        phase_ids.extend(ids)
    profile_root = job/'output/revdsd_periodic_budget_qualification'
    periodic = json.loads((profile_root/'qualification.json').read_text())
    fits = []
    grid = np.linspace(0., 2*np.pi, 1025)
    for label in ('C_O', 'OH_orientation'):
        row = next(r for r in periodic['profiles'] if r['case'] == 'R1_TS_1' and r['LAM'] == label)
        selected = row['selected_fit']; data = json.loads(Path(selected['artifact']).read_text())
        owner = AnchoredPeriodicEG if selected['family'] == 'anchored_periodic_eg' else RationalPeriodicEG
        fit = owner.from_dict(data)
        spec = np.load(job/'output/revdsd_DVR/R1_TS_1'/label/'spectrum.npz')
        fits.append(dict(label=label, potential=np.interp(grid, np.linspace(0, 2*np.pi, len(spec['potential_cm'])), spec['potential_cm']),
            moment=np.interp(grid, np.linspace(0, 2*np.pi, len(spec['inertia_amu_A2'])), spec['inertia_amu_A2']),
            gradient=float(fit.evaluate(np.array([0.]), derivative=1)[0]), origin=float(fit.evaluate(np.array([0.]))[0]),
            ground=float(spec['levels_cm'][0])))
    records = []
    qualified = json.loads((fields/'qualification.json').read_text())
    for row in qualified['rows']:
        nominal = row['nominal_arc']; label = 'TS' if nominal == 0 else 's'+format(nominal, '+.2f')
        a = dict(np.load(fields/label/'field.npz')); xyz = a['xyz']
        Bjet = NativeInternalDisplacement(definition, xyz).value(xyz)
        B = Bjet[1].T; second = Bjet[2]
        G = (B/weights)@B.T; J = (B.T/weights[:, None])@np.linalg.inv(G)
        D = a['displacements_angstrom']
        frame = np.sqrt(weights[:, None])*D; frame /= np.linalg.norm(frame, axis=0)
        permutation = linear_sum_assignment(-abs(reference['vectors'].T@frame))[1]
        frame = frame[:, permutation]; w = a['frequencies_cm'][permutation]
        signs = np.where(np.diag(reference['vectors'].T@frame) < 0, -1., 1.)
        frame *= signs
        rotation, transport = orthogonal_mode_transport(reference['vectors'], frame)
        m, meta = transport_quadratic_occupation_model(model0, reference['frequencies_cm'], w,
            rotation, reference_electronic_cm=0., local_electronic_cm=0.)
        if nominal == 0:
            arc = 0.; electronic = float(source['electronic_hartree'])
            m = model0
        else:
            folder = base/'same_level_IRC_HPC/five_hessians'/label
            identity = json.loads((folder/'identity.json').read_text())
            arc = identity['actual_arc_A_sqrt_amu']/bohr
            electronic = float(np.load(folder/'hessian.npz')['energy_hartree'])
        sam = frame/np.sqrt(weights[:, None]); g = a['gradient'].ravel(); H = a['cartesian_hessian']
        qg = J.T@g
        covH = H-np.einsum('a,ija->ij', qg, second)
        K = sam.T@covH@sam
        if min(np.linalg.eigvalsh(K)) <= 0: raise ValueError('positive conditional SAM block required')
        normal_row = ((source['displacements_angstrom'][:,0]*weights)@J if nominal == 0 else g@J)
        normal_row /= np.linalg.norm(normal_row)
        section = np.vstack((normal_row, B[phase_ids]@J, sam.T@(weights[:,None]*J)))
        angular_columns = J@np.linalg.inv(section)[:,1:3]
        if max(abs(normal_row@np.linalg.solve(J.T@J,J.T@angular_columns)).ravel()) > 1e-7:
            raise ValueError('angular displacement leaves the IRC-transverse section')
        lam = []
        for i, fit in enumerate(fits):
            v = angular_columns[:,i]
            mixed = sam.T@covH@v
            relaxed = v@covH@v-mixed@np.linalg.solve(K, mixed)
            relaxed_v = v-sam@np.linalg.solve(K, mixed)
            moment = zero_j_moment(xyz, relaxed_v.reshape(xyz.shape), mass)
            lam.append(dict(curvature_cm=float(relaxed*cm), torque_cm=float(g@v*cm), moment=float(moment)))
        records.append(dict(label=label, arc=arc, model=m, frame=frame, frequencies=w,
            ground=row['resonance_free_ground']['zero_point_cm'],
            electronic=(electronic-float(source['electronic_hartree']))*cm,
            lam=lam, minimum_principal_overlap=float(min(transport['singular_values']))))
    records.sort(key=lambda r: r['arc']); center = next(i for i,r in enumerate(records) if r['arc'] == 0.)
    lam_audit = []
    for record in records:
        record['lam_ground'] = 0.
        for i, fit in enumerate(fits):
            current = record['lam'][i]; anchor = records[center]['lam'][i]
            amplitude = current['curvature_cm']/anchor['curvature_cm']
            potential = amplitude*(fit['potential']-fit['origin'])+(current['torque_cm']-amplitude*fit['gradient'])*np.sin(grid)
            moment = fit['moment']*current['moment']/anchor['moment']
            levels = []
            for size in (101, 161):
                levels.append(np.asarray(periodic_rotor_levels_variable_inertia(grid, potential, moment, basis_size=size)['levels_cm']))
            if record['arc'] == 0.:
                ground = fit['ground']
            else: ground = float(levels[-1][0])
            record['lam_ground'] += ground
            lam_audit.append(dict(node=record['label'], LAM=fit['label'], amplitude=amplitude,
                ground_cm=ground, first_ten_grid_change_cm=float(max(abs(levels[0][:10]-levels[1][:10]))),
                moment_scale=current['moment']/anchor['moment']))
    acquired = np.load(base/'same_level_IRC_HPC/accepted_finite_prefix.npz')
    s = np.r_[acquired['signed_arc_A_sqrt_amu']/bohr, 0.]
    xyz = np.concatenate([acquired['xyz_A'], source['xyz'][None]])
    order = np.argsort(s); s = s[order]
    y = (xyz[order]*np.sqrt(mass)[None,:,None]/bohr).reshape(len(s), -1)
    arcs = np.array([r['arc'] for r in records])
    raw = np.load(job/'output/revdsd_CH_path/HPC_core_tail_domain_qualification/finite_path.npz')
    raw_audit = json.loads((job/'output/revdsd_CH_path/HPC_core_tail_domain_qualification/geometry_audit.json').read_text())
    masses = {'derivative': raw['effective_mass_ratio']}
    for degree in (3, 5):
        fits_xyz = [UnivariateSpline(s, col, k=degree, s=0) for col in y.T]
        d1 = np.column_stack([f(arcs, 1) for f in fits_xyz]); d2 = np.column_stack([f(arcs, 2) for f in fits_xyz])
        speed2 = np.sum(d1*d1, axis=1)
        k = (d2-d1*(np.sum(d1*d2, axis=1)/speed2)[:,None])/speed2[:,None]
        components = np.array([r['frame'].T@v for r,v in zip(records,k)])
        norm = np.linalg.norm(components, axis=1)
        turning = np.sqrt(kinetic_scale_cm()/np.sqrt(np.sum((components/norm[:,None])**2*np.array([r['frequencies'] for r in records])**2, axis=1)))
        # Retain the local QFF cubic curvature and its harmonic turning distance
        # at the saddle, shared with SCTST; only off-saddle differentiation differs.
        norm[center] = raw_audit['curvature'][center]
        turning[center] = raw_audit['turning_distance'][center]
        exponent = np.minimum(-2*norm*turning-(norm*turning)**2+np.gradient(turning, arcs, edge_order=2)**2, 0.)
        masses['geometry_'+str(degree)] = np.exp(exponent)
    result = dict(records=records, mass=masses, fits=fits, nf=nf, center=center,
        electronic_origin_cm=float(source['electronic_hartree'])*cm,
        barrier=barrier_reference(job, 'Stanton_ab_initio'), lam_audit=lam_audit,
        source_normal_form_sha256=digest(base/'native_anharmonic_field/normal_form.pickle'))
    packet.write_bytes(pickle.dumps(result))
    save(root/'preparation.json', dict(nodes=[dict(label=r['label'], arc=r['arc'],
        ground_cm=r['ground'], lam_ground_cm=r['lam_ground'], minimum_principal_overlap=r['minimum_principal_overlap']) for r in records],
        masses=masses, LAM=lam_audit, new_electronic_points=0, new_DVR_angles=0,
        occupation_transport='diagonal frozen TS HDC normal-form operator; local harmonic frame and frequencies',
        periodic_transport='stationary relaxed analytic shape; local Schur curvature, torque and metric scale',
        SAM_relaxation_subtracted_twice=False))
    return result


def run(job, mass_policy, subdivisions, de, shell, microcanonical=False, inner=.1, outer=.8, coordinate_choice=None, return_inputs=False):
    if socket.getfqdn() != 'oracle.sns.it': raise RuntimeError('Verified Oracle required')
    pack = prepare(job)
    import numpy as np
    from scipy.special import logsumexp
    from scipy.integrate import simpson
    from scipy.interpolate import PchipInterpolator
    from scipy.constants import h, k, atomic_mass
    from numba import njit
    import hashlib
    from matrix_kinetics.advanced_tunneling import SCTPath, kinetic_scale_cm
    from matrix_kinetics.quartic_path_core import constant_mass_coordinate
    from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
    from matrix_kinetics.switched_continuation import SwitchedPathContinuation
    from matrix_kinetics.rates import HC_OVER_KB_CM_K, C_CM_S
    from matrix_trinity.mixed_statistical import occupation_shells
    from matrix_trinity.statistical_partition import matched_occupation_partition, matched_occupation_energies
    from matrix_trinity.hdc_polynomial import transition_state_hdc_polynomial_energy
    from matrix_trinity.ground_state_energy import saddle_channel_ground_energy
    from matrix_trinity.occupation_transport import orthogonal_mode_transport, transport_quadratic_occupation_model
    from matrix_sentinel.quantum_wang_landau import _certified_polynomial_cutoff
    from matrix_sentinel.quantum_rewl import sample_integer_windowed_wang_landau
    from matrix_rovib.statistical_convolution import convolve_discrete_measure
    from oh_ch3oh_sctst_rates import load_reference_function
    from oh_ch3oh_rate_statistics import T
    from qualify_oh_ch3oh_stationary import MASS
    from acquire_oh_ch3oh_internal_fields import save
    T=np.asarray(T); beta=HC_OVER_KB_CM_K/T
    root=job/'output/CH_revdsd_Stanton_continuation_v2'; spectral=root/('shell_'+str(shell)); spectral.mkdir(exist_ok=True)
    records=pack['records']; center=pack['center']; barrier=pack['barrier']['spin_free_barrier_cm']
    nf=pack['nf']; lam0=records[center]['lam_ground']
    reference_measure_model=replace(transition_state_hdc_polynomial_energy(nf,0.),
        zero_point_cm=saddle_channel_ground_energy(nf,0.)-pack['electronic_origin_cm']+barrier+lam0)
    if coordinate_choice:
        alternate=root/'coordinate_choices'/coordinate_choice
        nf=pickle.loads((alternate/'normal_form.pickle').read_bytes())
        if not np.allclose(nf.field.signed_frequencies_cm,pack['nf'].field.signed_frequencies_cm,rtol=0,atol=1e-7):
            raise ValueError('Frozen occupation measure requires the same ordered harmonic states')
        frame=np.load(job/'output/revdsd_CH_path/mode_frame.npz')
        reference_model=transition_state_hdc_polynomial_energy(nf,0.)
        for record in records:
            R,_=orthogonal_mode_transport(frame['vectors'],record['frame'])
            record['model'],_=transport_quadratic_occupation_model(reference_model,frame['frequencies_cm'],
                record['frequencies'],R,reference_electronic_cm=0.,local_electronic_cm=0.)
    models=[replace(transition_state_hdc_polynomial_energy(nf,I),zero_point_cm=saddle_channel_ground_energy(nf,I)-pack['electronic_origin_cm']+barrier+lam0) for I in (-1.,0.,1.)]
    model=models[1]; states=np.array(list(occupation_shells(15,shell)),int)
    lo,A,hi=[m.energies(states) for m in models]; B=(hi-lo)/2; C=(hi+lo)/2-A
    core_valid=(B>0)&(C>0)
    values=[]; cutoffs=[]
    for record in records:
        for cutoff in range(shell,-1,-1):
            try:
                matched=matched_occupation_partition(record['model'],inverse_temperatures=beta,max_total_quanta=cutoff,max_partition_states=150000)
                break
            except ValueError: continue
        else: raise ValueError('No increasing diagonal occupation reservoir')
        energy=matched_occupation_energies(record['model'],states,matched)-record['model'].zero_point_cm
        values.append(energy+record['ground']+record['electronic']+barrier+record['lam_ground']); cutoffs.append(cutoff)
    values=np.asarray(values)
    arcs=np.array([r['arc'] for r in records]); mass=pack['mass'][mass_policy]
    path=SCTPath(arcs,values[:,0],mass,np.zeros(len(arcs)),np.zeros(len(arcs)),
        'resonance-free VPT2 ground plus transported HDC occupations','revDSD:ESALC-I:two-periodic-LAM',
        'curvilinear_surface',True,True)
    x=constant_mass_coordinate(path)
    stat=job/'output/revdsd_rate_sectors'; dvr=job/'output/revdsd_DVR'
    meth=json.loads((stat/'methanol/statistics.json').read_text()); oh=json.loads((stat/'OH_rovibronic.json').read_text())
    ml=np.load(dvr/'methanol/C_O/spectrum.npz')['levels_cm']; mr=np.load(job/'output/rate_assembly/revDSD_methanol/quantum_rotor.npz')
    rot=np.load(job/'output/rate_assembly/revDSD_R1_TS_1/quantum_rotor.npz')
    R0=meth['zero_point_cm']+float(ml[0])+oh['absolute_ground_cm']
    logden=np.array(meth['complete_log_partition'])+logsumexp(-beta[:,None]*ml,axis=1)-np.log(3.)+mr['log_partition']+np.array(oh['log_partition_excitation'])-beta*oh['absolute_ground_cm']
    if coordinate_choice:
        alternative=json.loads((alternate/'methanol_comparison.json').read_text())
        logden+=np.asarray(alternative['new_log_partition'])-np.asarray(alternative['old_log_partition'])
    mu=MASS[:6].sum()*MASS[-2:].sum()/MASS.sum()*atomic_mass
    volume=1.5*np.log(h*h/(2*np.pi*mu*k*T))+np.log(1e6)+np.log(2.)
    sectors=[]
    for label in ('C_O','OH_orientation'):
        levels=np.load(dvr/'R1_TS_1'/label/'spectrum.npz')['levels_cm']
        sectors.append(dict(label=label,energies_cm=levels-levels[0],weights=np.ones(len(levels))))
    def serial(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,dict):return {k:serial(x) for k,x in v.items()}
        if isinstance(v,(list,tuple)):return [serial(x) for x in v]
        return v
    ns=dict(np=np,Path=Path,pickle=pickle,hashlib=hashlib,json=json,T=T,HC_OVER_KB_CM_K=HC_OVER_KB_CM_K,C_CM_S=C_CM_S,simpson=simpson,
        logsumexp=logsumexp,convolve_discrete_measure=convolve_discrete_measure,matched_occupation_partition=matched_occupation_partition,
        _certified_polynomial_cutoff=_certified_polynomial_cutoff,serial=serial,DEST=root,njit=njit)
    def sampler(fundamentals,x_matrix,**controls):
        controls['energy_bins']=max(controls['energy_bins'],int(np.ceil(controls['energy_max_cm']/min(fundamentals)))+2)
        return sample_integer_windowed_wang_landau(fundamentals,x_matrix,**controls)
    ns['sample_integer_windowed_wang_landau']=sampler
    measure=load_reference_function(job/'runtime/frozen_compute_reference_lam_rates.py','frozen_measure',ns)
    assemble=load_reference_function(job/'runtime/frozen_reference_sctst_sct.py','complete_statistics',ns)
    probabilities=load_reference_function(job/'runtime/frozen_hch4_comparison.py','uniform_probabilities',ns)
    grid=load_reference_function(job/'runtime/frozen_hch4_comparison.py','_grid',ns)
    previous=job/'output/CH_revdsd_stationary_flux/Stanton_ab_initio'/('admissible_shell_'+str(shell))
    for stem in ('frozen_WL_measure.npz','frozen_WL_measure.json'):
        if not (spectral/stem).exists():shutil.copy2(previous/stem,spectral/stem)
    weights,wl=measure(reference_measure_model,states,shell,spectral)
    E=R0+np.arange(0.,35000.+de/2,de); scale=np.sqrt(2/kinetic_scale_cm())
    name=mass_policy+'_dx'+str(subdivisions)+'_de'+format(de,'g')
    if (inner,outer) != (.1,.8): name+='_switch'+format(inner,'g')+'_'+format(outer,'g')
    if coordinate_choice:name+='_coordinates_'+coordinate_choice
    cache=spectral/(name+'_probabilities.npz')
    if cache.exists():
        stored=np.load(cache); table=stored['probabilities']; metadata=json.loads(str(stored['metadata']))
    else:
        table=np.zeros((len(states),3,len(E))); metadata=[]
        for i in range(len(states)):
            cp=replace(path,adiabatic_potential_cm=values[:,i])
            floor=max(float(values[0,i]),float(values[-1,i]),R0)
            gx=grid(np.r_[x,0.],subdivisions)
            pure=probabilities(gx,PchipInterpolator(x,values[:,i])(gx),E,scale); pure[E<=floor]=0.
            table[i,0]=pure; table[i,1]=pure
            if core_valid[i]:
                core=ActionEquivalentEckartCore(float(A[i]),float(B[i]),float(C[i]))
                joined=SwitchedPathContinuation(cp,core,inner_drop_fraction=inner,outer_drop_fraction=outer)
                gx=grid(np.r_[x,0.,-np.array(joined.windows[0]),joined.windows[1]],subdivisions)
                hybrid=probabilities(gx,joined.potential(gx),E,scale);hybrid[E<=floor]=0.
                table[i,1]=hybrid
                deficit=E-A[i];disc=B[i]**2+4*C[i]*deficit
                from scipy.special import expit
                action=2*deficit/(B[i]+np.sqrt(np.maximum(disc,0.)))
                table[i,2]=np.where(disc>=0,expit(2*np.pi*action),0.)
                metadata.append(joined.metadata())
            if i%25==0:print(name,'channel',i,'/',len(states),flush=True)
        np.savez_compressed(cache,probabilities=table,metadata=json.dumps(serial(metadata)))
    data=dict(T=T,states=states,weights=weights,model=model,maximum=shell,origin=R0,
        logvolume=volume,logden=logden,rotation_energy=rot['energies_cm'],rotation_weights=rot['weights'],
        extra_spectral_sectors=sectors,keep=np.ones(len(states),bool),output_directory=spectral,case='CH_Stanton_revDSD')
    if return_inputs:
        return dict(data=data,E=E,table=table,values=values,path=path,x=x,A=A,B=B,C=C,
            core_valid=core_valid,pack=pack,assemble=assemble,probabilities=probabilities,
            grid=grid,scale=scale,beta=beta,T=T,matched_partition=matched_occupation_partition)
    if microcanonical:
        data['output_directory']=spectral/(name+'_microcanonical')
    result=assemble(data,E,table,save_spectra=microcanonical)
    excluded=table[:,1:2,:].copy();excluded[~core_valid]=0.
    retained=assemble(dict(data,keep=core_valid),E,excluded,save_spectra=False)
    result['SCT_only_channel_flux_fraction']=1-retained['rates'][0]/result['rates'][1]
    result.update(temperatures_K=T,names=['SCT','SCTST+SCT','retained_local_SCTST'],units='cm3 molecule^-1 s^-1',
        mass_policy=mass_policy,subdivisions=subdivisions,energy_step_cm=de,
        switch_fractions=[inner,outer],
        coordinate_choice=coordinate_choice or 'reference_inverse_R',
        frozen_occupation_measure_policy='same physical ordered harmonic states; original finite WL measure retained for paired coordinate controls',
        total_channels=len(states),SCT_only_channels=int(sum(~core_valid)),all_channels_retained_in_hybrid=True,
        path_occupation_domains=cutoffs,barrier_reference=pack['barrier'],
        finite_path_endpoint_thresholds_cm=values[[0,-1]].T,
        source_scope='acquired finite IRC; endpoint channel thresholds used; no global asymptotic certificate',
        occupation_transport='diagonal frozen TS HDC operator with local harmonic frames',
        LAM_transport='Hessian Schur curvature, torque and inertia scaling of the two relaxed periodic fits',
        exact_molecular_dynamics=False,absolute_molecular_accuracy_qualified=False,
        saddle_multiplicity=1,extra_methyl_factor=False,new_electronic_points=0,new_DVR_angles=0,
        source_normal_form_sha256=pack['source_normal_form_sha256'])
    save(spectral/(name+('_microcanonical' if microcanonical else '')+'_rates.json'),result)
    print('RATES',name,serial(result['rates']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True)
    p.add_argument('--mass',choices=['geometry_3','geometry_5','derivative'],default='geometry_3')
    p.add_argument('--subdivisions',type=int,default=4);p.add_argument('--de',type=float,default=5.)
    p.add_argument('--shell',type=int,default=2)
    p.add_argument('--inner',type=float,default=.1);p.add_argument('--outer',type=float,default=.8)
    p.add_argument('--coordinate-choice',choices=['linear_mix','linear_R','morse_R','cos_A'])
    p.add_argument('--microcanonical',action='store_true');a=p.parse_args()
    run(a.job,a.mass,a.subdivisions,a.de,a.shell,a.microcanonical,a.inner,a.outer,a.coordinate_choice)
