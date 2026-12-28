"""Occupation-resolved SCT and admissible SCTST--SCT continuation.

An inadmissible local normal-form branch retains its full occupation weight
and uses its calculated SCT path. No negative slope is reflected or deleted.
Every replacement is reported and contributes to the final flux audit.
"""
from pathlib import Path
import argparse,json,pickle,hashlib,sys,csv
from dataclasses import replace
from acquire_oh_ch3oh_internal_fields import save
from oh_ch3oh_periodic_geometry import configure_dvr
from oh_ch3oh_sctst_rates import load_reference_function


def run(job,channel,subdivisions=4,de=2.5,maximum=4,barrier_shift_cm=0.,scenario=None,return_inputs=False):
    configure_dvr(job)
    for source in sorted((job/'rate_owner/packages').glob('*/src')):sys.path.insert(0,str(source))
    import numpy as np
    from numba import njit
    from scipy.interpolate import PchipInterpolator
    from scipy.integrate import simpson
    from scipy.special import logsumexp,expit
    from scipy.constants import h,k,atomic_mass
    from matrix_trinity.mixed_statistical import occupation_shells
    from matrix_trinity.statistical_partition import matched_occupation_partition,matched_occupation_energies
    from matrix_trinity.hdc_polynomial import transition_state_hdc_polynomial_energy
    from matrix_trinity.ground_state_energy import saddle_channel_ground_energy
    from matrix_sentinel.quantum_wang_landau import _certified_polynomial_cutoff
    from matrix_sentinel.quantum_rewl import sample_integer_windowed_wang_landau
    from matrix_rovib.statistical_convolution import convolve_discrete_measure
    from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
    from matrix_kinetics.switched_continuation import SwitchedPathContinuation
    from matrix_kinetics.quartic_path_core import constant_mass_coordinate
    from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
    from matrix_kinetics.rates import HC_OVER_KB_CM_K,C_CM_S
    from qualify_oh_ch3oh_stationary import MASS
    from oh_ch3oh_rate_statistics import T
    T=np.array(T);beta=HC_OVER_KB_CM_K/T;root=job/'output/rate_assembly';ts=root/(channel+'_TS_1');folder=root/channel/'IRC_transverse'
    source_folder=folder
    path=pickle.loads((source_folder/'SCT_path.pickle').read_bytes());pack=pickle.loads((source_folder/'path_models.pickle').read_bytes())
    if scenario:
        if Path(scenario).name!=scenario:raise ValueError('scenario must be a single directory name')
        folder=source_folder/scenario;folder.mkdir(exist_ok=True)
    if not np.isfinite(barrier_shift_cm):raise ValueError('finite barrier shift required')
    if barrier_shift_cm and not scenario:raise ValueError('a changed barrier requires a separate scenario')
    nf=pickle.loads((ts/'normal_form.pickle').read_bytes());ref=json.loads((job/'output/reactant_asymptote.json').read_text());Eref=ref['reference_energy_hartree']*219474.6313705
    center=int(np.argmin(abs(pack['knots'])));model=pack['models'][center]
    model=replace(model,zero_point_cm=model.zero_point_cm+float(path.adiabatic_potential_cm[np.argmin(abs(path.arc_bohr_sqrt_amu))])-Eref-pack['models'][center].zero_point_cm)
    # Explicit levels and the same disjoint regularized reservoirs at each knot.
    states=np.array(list(occupation_shells(len(model.fundamentals_cm),maximum)),int);knots=pack['knots']
    values=[];domains=[]
    for i,m in enumerate(pack['models']):
        for cutoff in range(maximum,-1,-1):
            try:matched=matched_occupation_partition(m,inverse_temperatures=beta,max_total_quanta=cutoff,max_partition_states=150000);break
            except ValueError:continue
        else:raise ValueError('no increasing path occupation model')
        values.append(matched_occupation_energies(m,states,matched));domains.append(cutoff)
    # Restore electronic and LAM ground origins from the qualified ground path.
    ground_knots=PchipInterpolator(path.arc_bohr_sqrt_amu,path.adiabatic_potential_cm)(knots)-Eref
    energies=np.array(values)-np.array([m.zero_point_cm for m in pack['models']])[:,None]+ground_knots[:,None]
    values=PchipInterpolator(knots,energies,axis=0)(path.arc_bohr_sqrt_amu)
    lamroot=job/'output/irc_periodic';sectors=[];lamground=0.
    for label in ['C_O','OH_orientation']:
        q=json.loads((lamroot/(channel+'_TS_1')/label/'shared_shape_SAM_qualification.json').read_text());n=q['total_SAM_count']
        a=np.load(lamroot/(channel+'_TS_1')/label/'shared_shape_DVR'/('modes_'+'_'.join(map(str,range(n)))+'.npz'));levels=a['levels_cm'];lamground+=float(levels[0])
        sigma=3. if channel=='R2' and label=='C_O' else 1.
        sectors.append(dict(label=label,energies_cm=levels-levels[0],weights=np.full(len(levels),1/sigma)))
    def core_model(I):return replace(transition_state_hdc_polynomial_energy(nf,I),zero_point_cm=saddle_channel_ground_energy(nf,I)-Eref+lamground)
    A=core_model(0.).energies(states);lo=core_model(-1.).energies(states);hi=core_model(1.).energies(states);B=(hi-lo)/2;C=(hi+lo)/2-A
    core_valid=(B>0)&(C>0)
    values=values+barrier_shift_cm;A=A+barrier_shift_cm
    path=replace(path,adiabatic_potential_cm=path.adiabatic_potential_cm+barrier_shift_cm)
    ns=dict(np=np,Path=Path,pickle=pickle,hashlib=hashlib,json=json,T=T,HC_OVER_KB_CM_K=HC_OVER_KB_CM_K,C_CM_S=C_CM_S,
        simpson=simpson,logsumexp=logsumexp,convolve_discrete_measure=convolve_discrete_measure,matched_occupation_partition=matched_occupation_partition,
        _certified_polynomial_cutoff=_certified_polynomial_cutoff,DEST=root,njit=njit)
    def serial(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,dict):return {a:serial(b) for a,b in x.items()}
        if isinstance(x,(tuple,list)):return [serial(b) for b in x]
        return x
    ns['serial']=serial
    def sampler(fundamentals,x_matrix,**controls):
        controls['energy_bins']=max(controls['energy_bins'],int(np.ceil(controls['energy_max_cm']/min(fundamentals)))+2)
        return sample_integer_windowed_wang_landau(fundamentals,x_matrix,**controls)
    ns['sample_integer_windowed_wang_landau']=sampler
    measure=load_reference_function(job/'runtime/frozen_compute_reference_lam_rates.py','frozen_measure',ns)
    assemble=load_reference_function(job/'runtime/frozen_reference_sctst_sct.py','complete_statistics',ns)
    probabilities=load_reference_function(job/'runtime/frozen_hch4_comparison.py','uniform_probabilities',ns)
    grid=load_reference_function(job/'runtime/frozen_hch4_comparison.py','_grid',ns)
    spectral=folder/'spectra';spectral.mkdir(exist_ok=True);weights,wl=measure(model,states,maximum,source_folder/'spectra')
    meth=json.loads((root/'methanol/statistics.json').read_text());oh=json.loads((root/'OH/statistics.json').read_text())
    ml=np.load(job/'output/reduced_periodic/methanol/C_O/shared_shape_DVR/modes_none.npz')['levels_cm']
    qR=np.array(meth['complete_log_partition'])+np.array(oh['complete_log_partition'])+logsumexp(-beta[:,None]*ml,axis=1)-np.log(3.)
    for name in ['methanol','OH']:qR+=np.load(root/name/'quantum_rotor.npz')['log_partition']
    R0=meth['zero_point_cm']+oh['zero_point_cm']+float(ml[0]);mu=MASS[:6].sum()*MASS[-2:].sum()/MASS.sum()*atomic_mass
    volume=1.5*np.log(h*h/(2*np.pi*mu*k*T))+np.log(1e6)-np.log1p(np.exp(-beta*139.7))
    rot=np.load(ts/'quantum_rotor.npz');E=R0+np.arange(0.,35000.+de/2,de);x=constant_mass_coordinate(path);gS=grid(np.r_[x,0.],subdivisions);scale=np.sqrt(2/kinetic_scale_cm())
    data=dict(T=T,states=states,weights=weights,model=model,maximum=maximum,origin=R0,logvolume=volume,logden=qR,
        rotation_energy=rot['energies_cm'],rotation_weights=rot['weights'],extra_spectral_sectors=sectors,
        keep=np.ones(len(states),bool),output_directory=spectral,case=channel)
    if return_inputs:
        return dict(data=data,E=E,values=values,path=path,x=x,A=A,B=B,C=C,core_valid=core_valid,
                    assemble=assemble,probabilities=probabilities,grid=grid,scale=scale,beta=beta,T=T)
    output=spectral/('probabilities_dx'+str(subdivisions)+'_de'+format(de,'g')+'.npz')
    names=['SCT','SCTST+SCT']+(['SCTST'] if np.all(core_valid) else [])
    if output.exists():
        a=np.load(output);table=a['probabilities'];fallback=a['fallback'];reasons=json.loads(str(a['reasons']))
        saved_shift=float(a['barrier_shift_cm']) if 'barrier_shift_cm' in a else 0.
        if scenario and 'barrier_shift_cm' not in a:
            journal=folder/('rates_dx'+str(subdivisions)+'_de'+format(de,'g')+'.json')
            saved_shift=json.loads(journal.read_text())['barrier_shift_cm']
        if not np.isclose(saved_shift,barrier_shift_cm,rtol=0,atol=1.e-10):
            raise ValueError('cached probabilities belong to a different barrier shift')
    else:
        table=np.zeros((len(states),len(names),len(E)));fallback=np.zeros(len(states),bool);reasons={}
        for j in range(len(states)):
            cp=replace(path,adiabatic_potential_cm=values[:,j],allow_endpoint_maximum=True)
            floor=max(float(values[0,j]),float(values[-1,j]),R0)
            p=probabilities(gS,PchipInterpolator(x,values[:,j])(gS),E,scale);p[E<=floor]=0.
            table[j,0]=p;table[j,1]=p
            reason=None
            if not core_valid[j]:reason='nonpositive local reactive slope or curvature coefficient'
            else:
                try:
                    core=ActionEquivalentEckartCore(float(A[j]),float(B[j]),float(C[j]));joined=SwitchedPathContinuation(cp,core,inner_drop_fraction=.1,outer_drop_fraction=.8)
                    gx=grid(np.r_[x,0.,-np.array(joined.windows[0]),joined.windows[1]],subdivisions)
                    pjoin=probabilities(gx,joined.potential(gx),E,scale);pjoin[E<=floor]=0.;table[j,1]=pjoin
                except ValueError as error:reason=str(error)
            if reason is not None:fallback[j]=True;reasons[reason]=reasons.get(reason,0)+1
            if len(names)==3:
                deficit=E-A[j];disc=B[j]**2+4*C[j]*deficit;action=2*deficit/(B[j]+np.sqrt(np.maximum(disc,0.)))
                table[j,2]=np.where((disc>=0)&(E>floor),expit(2*np.pi*action),0.)
            if j%500==0:print(channel,'spectra',j,'/',len(states),flush=True)
        np.savez_compressed(output,probabilities=table,fallback=fallback,reasons=json.dumps(reasons),barrier_shift_cm=barrier_shift_cm)
    result=assemble(data,E,table)
    (np.einsum('ls,smt->lmt',weights[:,fallback],np.array([simpson(table[fallback]*np.exp(-b*(E-R0)),x=E,axis=2) for b in beta]).transpose(1,2,0))
                   if np.any(fallback) else np.zeros((len(weights),len(names),len(beta))))
    result.update(barrier_shift_cm=barrier_shift_cm,scenario=scenario,temperatures_K=T,names=names,units='cm3 molecule^-1 s^-1',fallback_channels=int(sum(fallback)),fallback_reasons=reasons,
        all_channels_retained=True,local_validity_policy='calculated SCT channel when local SCTST branch or overlap is inadmissible; no sign repair',
        path_occupation_domains=domains,source_PES_calls=0,new_DVR_angles=0,path_geometry='physical IRC curvature from Hessian/gradient; exact stationary cubic limit',
        continuation_numerically_qualified=False,absolute_molecular_accuracy_qualified=False,finite_path_support=True,
        saddle_reference_standalone_SCTST_valid=bool(np.all(core_valid)))
    save(folder/('rates_dx'+str(subdivisions)+'_de'+format(de,'g')+'.json'),result)
    with (folder/'rates.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['T_K',*names])
        for i,t in enumerate(T):writer.writerow([t,*result['rates'][:,i]])
    print(channel,'COMPLETE ASSEMBLY',result['rates'],'fallback',result['fallback_channels'],reasons,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--channel',choices=['R1','R2'],required=True);p.add_argument('--subdivisions',type=int,default=4);p.add_argument('--de',type=float,default=2.5);p.add_argument('--maximum',type=int,default=4);p.add_argument('--barrier-shift-cm',type=float,default=0.);p.add_argument('--scenario');a=p.parse_args();run(a.job,a.channel,a.subdivisions,a.de,a.maximum,a.barrier_shift_cm,a.scenario)
