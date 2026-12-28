"""Physical-metric native ZAFF rates, with and without Pollak energy shift.

Lowest-channel rates plus explicit unitarity bounds for other adiabatic
channels. The bound qualifies a stated independent-channel model, not exact
multidimensional quantum dynamics. Inputs and electronic budget are frozen.
"""
from qualify_native_zaff_pollak_rates import (
    ActionLogitCurve,
    CM as CM,
    D as D,
    HC_OVER_KB_CM_K as HC_OVER_KB_CM_K,
    MASS_H as MASS_H,
    OUT as OUT,
    PUBLISHED as PUBLISHED,
    PollakC1Continuation,
    ROOT,
    SCTPath as SCTPath,
    SonicVPT2Input,
    TransitionStateField,
    atomic_mass as atomic_mass,
    h as h,
    json,
    json_value as json_value,
    k as k,
    kinetic_scale_cm as kinetic_scale_cm,
    load_native as load_native,
    metric,
    miller_action_decomposition,
    minimize_scalar,
    np,
    potential_jet,
    quad as quad,
    solve_transition_state_normal_form,
    time,
    xyz as xyz,
)
from native_zaff_projected_surface import rebuild,normal_slice_vpt2,native_mass_metric_irc
from matrix_trinity.sonic_thermochemistry import solve_sonic_hdcpt2
from matrix_trinity.statistical_partition import matched_partition_moments
from matrix_dvr.regularized_modes import regularized_mode_levels
from matrix_kinetics.rates import C_CM_S
from run_bkmp3_path_rates import vector_log_transmission


def minimum_partition(parent,T):
    B=np.array([-.5,1.])*np.sqrt(2/MASS_H)
    opt=minimize_scalar(lambda t:parent.energy(xyz(np.array([30.,1.4])+B*t)),bounds=(-.05,.05),method='bounded')
    q=np.array([30.,1.4])+B*opt.x
    row,field=normal_slice_vpt2(parent,q,B,radius=.4,return_field=True)
    energy=parent.energy(xyz(row['relaxed_bonds_bohr']))*CM
    hdc=solve_sonic_hdcpt2(field,temperatures_K=tuple(T),partition_model='oscillator')
    levels=regularized_mode_levels(row['frequency_cm'],row['scaled_f3_cm'],row['scaled_f4_cm'],
        max_quanta=24,grid_points=240,half_width=8.,fundamental_anchor_cm=float(hdc.fundamentals_cm[0]),
        model='protected-gaussian',damping_radius=4.)
    excited=levels['excitation_levels_cm'].copy()
    excited[:3]=np.arange(3)*hdc.fundamentals_cm[0]+hdc.x_matrix_cm[0,0]*np.arange(3)*(np.arange(3)-1)
    if np.any(np.diff(excited)<=0):raise ValueError('nonmonotone low-HDC/high-regularized minimum spectrum')
    beta=HC_OVER_KB_CM_K/T;occupation=np.arange(25)[:,None];alllevels=row['zpe_cm']+excited
    part=matched_partition_moments(alllevels,np.arange(25),occupation,beta,
        lambda anchor,active:np.array([alllevels[-1]-alllevels[-2]]))
    return energy,part,dict(perturbative_zpe_cm=row['zpe_cm'],HDC_fundamental_cm=hdc.fundamentals_cm,
        HDC_x_cm=hdc.x_matrix_cm,excitation_levels_cm=excited,
        regularization='shared protected Gaussian / DVR high diagonal, HDC low 0..2',
        matched_partition=part,large_amplitude_modes=0,rotational_modes=0,
        rotation_reason='collinear two-internal-coordinate reference; no 3D rotor in this model')


def integrate(model,Emax,T,logqr,logtr,threshold,breaks):
    beta=HC_OVER_KB_CM_K/T;rates=[];errors=[]
    for b,qr,tr in zip(beta,logqr,logtr):
        value,error=quad(lambda E:np.exp(float(model.log_transmission(E))-b*(E-threshold)),threshold,Emax,
            points=[v for v in breaks if threshold<v<Emax],epsabs=1e-11,epsrel=1e-6,limit=600)
        factor=C_CM_S*np.exp(-qr-tr-b*threshold)
        rates.append(factor*value);errors.append(factor*error)
    return np.array(rates),np.array(errors)


def run(*, isotope="HHH", refine=False, reintegrate=False):
    OUT.mkdir(parents=True,exist_ok=True);start=time.perf_counter();raw=load_native(return_model=True)
    seed_labels=raw['coordinates'][:,1]-raw['coordinates'][:,0]
    if refine:seed_labels=np.sort(np.r_[seed_labels,.5*(seed_labels[1:]+seed_labels[:-1])])
    model,metadata=rebuild(raw,projection_labels=seed_labels);
    masses=[MASS_H]*3 if isotope=='HHH' else [2*MASS_H,MASS_H,MASS_H]
    Gmass=metric(masses);eg,U=np.linalg.eigh(Gmass);root=(U*np.sqrt(eg))@U.T
    labels=raw['coordinates'][:,1]-raw['coordinates'][:,0]
    if refine:labels=np.sort(np.r_[labels,.5*(labels[1:]+labels[:-1])])
    if reintegrate:
        native_arc,native_q,ircmeta=native_mass_metric_irc(model,raw['trace'](0.),masses,labels)
    else:
        native_q=np.array([raw['trace'](v) for v in labels])
        invroot=(U/np.sqrt(eg))@U.T
        # Physical kinetic coordinate of the declared frozen fitted path.
        native_arc=np.array([quad(lambda x:np.linalg.norm(invroot@raw['trace'](x,1)),0.,v,
            epsabs=1e-9,limit=300)[0] for v in labels])
        ircmeta=dict(path='frozen verified reference IRC with local normal-slice relaxation',
            native_IRC_reintegrated=False,physical_kinetic_metric=True,mass_amu=masses)
    T=np.array([150.,200.,250.,300.,400.,500.,600.,1000.]);beta=HC_OVER_KB_CM_K/T
    emin,part,minimum=minimum_partition(model.parent.fields[0],T)
    q=native_q;trace=raw['trace'];rows=[];controls=[];relaxed=[]
    output=dict(schema='matrix.native_zaff.pollak_rates.v1',temperatures_K=T,units='cm molecule^-1 s^-1',
        selected_model='native ZAFF composition with metric-normal IRC label and physical kinetic metric',
        surface_metadata=metadata,new_electronic_points=0,new_reference_PES_calls=0,SCT_effective_mass_used=False,
        electronic_minimum_origin_cm=emin,minimum=minimum,models={},transverse_rows=[],native_IRC=ircmeta,isotope=isotope,
        source_model_sha256=__import__('hashlib').sha256((ROOT/'benchmarks/clary_tunneling/native_zaff_projected_surface.py').read_bytes()).hexdigest())
    def save():
        output['elapsed_seconds']=time.perf_counter()-start
        (OUT/(f'rates_{isotope}'+('_refined' if refine else '')+'.json')).write_text(json.dumps(json_value(output),indent=2)+'\n')
    save()
    for i,z in enumerate(q):
        point=model(xyz(z));v=root@D.T@point.gradient_hartree_per_bohr
        if np.linalg.norm(v)<1e-8:
            _,vec=np.linalg.eigh(root@D.T@point.hessian_hartree_per_bohr2@D@root);v=vec[:,0]
        v/=np.linalg.norm(v)
        # The transverse surface freezes the declared geometrical IRC label.
        if not reintegrate:
            tang=invroot@trace(labels[i],1);tang/=np.linalg.norm(tang);v=tang
        B=root@np.array([-v[1],v[0]])
        try:
            row=normal_slice_vpt2(model,z,B,radius=.4);control=normal_slice_vpt2(model,z,B,radius=.25)
        except ValueError as error:
            output['failed_node']=dict(index=i,bonds_bohr=z.tolist(),reason=str(error));save();raise
        rows.append(row);controls.append(control);relaxed.append(row['relaxed_bonds_bohr']);output['transverse_rows'].append(row)
        if i%12==0:print('transverse node',i,'ZPE',row['zpe_cm'],flush=True);save()
    relaxed=np.array(relaxed)
    # Recompute the physical mass-weighted arc after the small slice relaxation.
    arc=native_arc
    center=int(np.argmin(abs(native_arc)))
    electronic=np.array([model.energy(xyz(z))*CM-emin for z in relaxed])
    V=electronic+np.array([r['zpe_cm'] for r in rows]);w=np.array([r['frequency_cm'] for r in rows])
    path=SCTPath(arc,V,np.ones(len(q)),np.sqrt(kinetic_scale_cm()/w),np.zeros(len(q)),
        'native_inverse_R_ground_VPT2','native-projected-ZAFF-H3','curvilinear_surface',True)
    parent=model.parent.fields[1];ts=trace(0.);jets,_=potential_jet(lambda z:parent.energy(xyz(z)),ts,.025)
    _,H,C,Q=jets
    nf=solve_transition_state_normal_form(TransitionStateField.from_trinity(
        SonicVPT2Input(H,C,Q,Gmass,np.zeros((2,)*3),np.zeros((2,)*4),0.,'complete'),
        barrier_energy_cm=parent.energy(xyz(ts))*CM-emin,basis_id='native-ZAFF-H3-TS'))
    decomp=miller_action_decomposition(nf,[0]);local=decomp['quantum_channel'];shift=decomp['quantum_shift_cm']
    tsrow=rows[center];included=tsrow['zpe_cm']-.5*tsrow['frequency_cm']-.25*tsrow['x_cm']
    threshold=minimum['perturbative_zpe_cm'];floor=max(V[0],V[-1]);top=max(V)
    sourceE=np.linspace(floor+1e-4,top,801)
    lp=vector_log_transmission(path,sourceE,'zct',order=48)
    source=ActionLogitCurve(sourceE,np.log(-np.expm1(lp))-lp,source_id='native-ZAFF-physical-metric-ground')
    depth=local.A_cm-threshold;contact=local.A_cm-.1*depth;span=.7*depth
    vertex=local.A_cm+local.B_cm**2/(4*abs(local.C_cm)) if local.C_cm<0 else local.A_cm+30000.
    Emax=local.A_cm+.95*(vertex-local.A_cm)
    mu=masses[0]*sum(masses[1:])/sum(masses);logtr=.5*np.log(2*np.pi*mu*atomic_mass*k*T)-np.log(h)-np.log(100.)
    for kind,delta,inc in [('without_Pollak',0.,0.),('with_Pollak',shift,included)]:
        records={}
        for factor in [.8,1.,1.2]:
            try:
                combined=PollakC1Continuation(source,local,quantum_shift_cm=delta,source_included_shift_cm=inc,
                    contact_energy_cm=contact,matching_span_cm=span*factor,physical_threshold_cm=threshold)
                cert=combined.qualification(Emax)
                rates,err=integrate(combined,Emax,T,part['log_partition'],logtr,threshold,[contact-span*factor,contact])
                records[str(factor)]=dict(rates=rates,quadrature_error=err,qualification=cert)
                print(kind,factor,'monotone',cert['monotonicity_passed'],'rates',rates,flush=True)
            except ValueError as error:records[str(factor)]=dict(failed=True,reason=str(error))
        output['models'][kind]=records;save()
    pref=C_CM_S*np.exp(-part['log_partition']-logtr)
    output.update(local_A_B_C_cm=[local.A_cm,local.B_cm,local.C_cm],Pollak_scalar_cm=shift,
        already_included_transverse_scalar_cm=included,integration_energy_limit_cm=Emax,
        upper_energy_tail_rate_bound=pref*np.exp(-beta*Emax)/beta,
        upper_excited_channel_rate_bound=pref*np.exp(-beta*(threshold+minimum['excitation_levels_cm'][1]))/beta/
            (1-np.exp(-beta*np.min(np.diff(minimum['excitation_levels_cm'])))),
        maximum_transverse_ZPE_radius_change_cm=float(max(abs(a['zpe_cm']-b['zpe_cm']) for a,b in zip(rows,controls))),
        maximum_transverse_holdout_cm=max(r['holdout_error_cm'] for r in rows),
        maximum_internal_Cartesian_ZPE_difference_cm=max(abs(r['coordinate_zpe_difference_cm']) for r in rows),
        maximum_normal_relaxation_bohr_sqrt_amu=max(abs(r['normal_shift']) for r in rows),
        absolute_quantum_accuracy_qualified=False,
        trace='ground channel plus explicit unitarity bounds for higher independent adiabatic channels',
        bound_scope='independent adiabatic-channel model only; not a bound on full quantum 2D dynamics')
    # Rate sensitivity of the same fixed fit to the local model-derivative
    # radius and the energy interpolation, without acquiring new PES points.
    output['numerical_controls']={}
    control_V=np.array([model.energy(xyz(r['relaxed_bonds_bohr']))*CM-emin+r['zpe_cm'] for r in controls])
    control_path=SCTPath(arc,control_V,np.ones(len(q)),np.sqrt(kinetic_scale_cm()/w),np.zeros(len(q)),
        'native_inverse_R_ground_VPT2','native-ZAFF-radius-control','curvilinear_surface',True)
    cE=np.linspace(max(control_V[0],control_V[-1])+1e-4,max(control_V),801)
    clp=vector_log_transmission(control_path,cE,'zct',order=48)
    control_source=ActionLogitCurve(cE,np.log(-np.expm1(clp))-clp,source_id='native-ZAFF-radius-control')
    coarse_source=ActionLogitCurve(sourceE[::2],source.logits[::2],source_id='native-ZAFF-energy-grid-control')
    for kind,delta,inc in [('without_Pollak',0.,0.),('with_Pollak',shift,included)]:
        checks={}
        for name,src in [('transverse_radius_025',control_source),('energy_grid_401',coarse_source)]:
            if kind=='with_Pollak' and name=='transverse_radius_025':
                c=controls[center];inc_control=c['zpe_cm']-.5*c['frequency_cm']-.25*c['x_cm']
            else:inc_control=inc
            try:
                instance=PollakC1Continuation(src,local,quantum_shift_cm=delta,source_included_shift_cm=inc_control,
                    contact_energy_cm=contact,matching_span_cm=span,physical_threshold_cm=threshold)
                cr,_=integrate(instance,Emax,T,part['log_partition'],logtr,threshold,[contact-span,contact])
                checks[name]=dict(rates=cr,relative_change=cr/output['models'][kind]['1.0']['rates']-1)
            except ValueError as error:checks[name]=dict(failed=True,reason=str(error))
        output['numerical_controls'][kind]=checks
    output['transverse_control_rows']=controls
    save();return output

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--isotope',choices=['HHH','DHH'],default='HHH');parser.add_argument('--refine',action='store_true');parser.add_argument('--reintegrate-irc',action='store_true')
    args=parser.parse_args();run(isotope=args.isotope,refine=args.refine,reintegrate=args.reintegrate_irc)
