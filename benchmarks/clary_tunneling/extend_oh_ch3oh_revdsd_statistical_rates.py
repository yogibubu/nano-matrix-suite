"""Acquired-data tests of path-dependent excited LAMs and positive tails.

No electronic evaluator is imported or called. A finite list of 512 rotor
pairs is fixed by the saddle spectra; unselected pairs retain the original
saddle convolution. Pair checkpoints are immutable and independently resumable.
"""
from pathlib import Path
import argparse
import json
import socket


def context(job):
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    from complete_oh_ch3oh_revdsd_stanton_rates import run
    c=run(job,'geometry_3',8,2.5,2,return_inputs=True)
    import matrix_trinity
    matrix_trinity.__path__.insert(0,str(job/'runtime/advanced_owner/matrix_trinity'))
    return c


def prepare(job):
    c=context(job)
    import numpy as np
    from matrix_dvr.msr import periodic_rotor_levels_variable_inertia
    from acquire_oh_ch3oh_internal_fields import save,digest
    root=job/'output/CH_revdsd_Stanton_advanced_20261031';root.mkdir(exist_ok=True)
    target=root/'LAM_spectra.npz'
    if target.exists():return
    pack=c['pack'];records=pack['records'];center=pack['center'];fits=pack['fits']
    grid=np.linspace(0,2*np.pi,1025);raw=[];errors=[]
    for record in records:
        local=[]
        for i,fit in enumerate(fits):
            a=record['lam'][i];ref=records[center]['lam'][i];scale=a['curvature_cm']/ref['curvature_cm']
            v=scale*(fit['potential']-fit['origin'])+(a['torque_cm']-scale*fit['gradient'])*np.sin(grid)
            inertia=fit['moment']*a['moment']/ref['moment']
            spectra=[np.asarray(periodic_rotor_levels_variable_inertia(grid,v,inertia,basis_size=n)['levels_cm']) for n in (101,161)]
            local.append(spectra[1][:101]-spectra[1][0]);errors.append((spectra[0]-spectra[0][0])-(spectra[1][:101]-spectra[1][0]))
        raw.append(local)
    gaps=np.asarray(raw)
    saddle=[]
    for label in ('C_O','OH_orientation'):
        z=np.load(job/'output/revdsd_DVR/R1_TS_1'/label/'spectrum.npz')['levels_cm'];saddle.append(z-z[0])
    saddle=np.asarray(saddle)
    # Exact saddle spectrum is the reference. Positive ratios follow the
    # ordered adiabatic DVR levels on the same fitted periodic potentials.
    gaps[:,:,1:]*=(saddle[:,1:]/gaps[center,:,1:])[None,:,:]
    if np.any(gaps<0):raise ValueError('ordered positive periodic excitation energies required')
    pair_energy=(saddle[0,:,None]+saddle[1,None,:]).ravel()
    order=np.argsort(pair_energy,kind='stable');pairs=np.array(np.unravel_index(order[:512],(101,101))).T
    energies=pair_energy[order[:512]]
    error=float(max(abs(np.asarray(errors).reshape(len(records),2,101)[:,:,:int(pairs.max()+1)]).ravel()))
    if error>.1:raise ValueError('excited DVR basis control fails without new angular acquisition')
    weights=np.exp(-c['beta'][:,None]*np.sort(pair_energy)[None,:]);Q=weights.sum(axis=1)
    coverage={str(n):(weights[:,:n].sum(axis=1)/Q) for n in (32,64,128,256,512)}
    np.savez_compressed(target,gaps_cm=gaps,pair_indices=pairs,pair_energies_cm=energies,
        full_LAM_partition=Q,temperature_K=c['T'],beta=c['beta'])
    save(root/'plan.json',dict(pair_count=512,selected_by='increasing total saddle periodic excitation energy',
        prefix_controls=[32,64,128,256,512],unselected_pairs='unchanged saddle spectral convolution',
        maximum_selected_single_rotor_index=int(pairs.max()),DVR_gap_basis_change_cm=error,
        saddle_population_coverage=coverage,source_spectra_sha256=digest(target),workers=4,
        new_electronic_points=0,new_DVR_source_angles=0,
        reactive_core='same SAM-dependent B/C; periodic excitation shifts intercept only',
        mass='same ground-state SCT mass for all periodic and SAM channels',
        threshold='same saddle excitation origin; acquired endpoint thresholds retained'))
    print('PREPARED LAM pairs',512,'coverage',coverage['512'],'DVR error',error,flush=True)


def worker(job,shard):
    c=context(job)
    import numpy as np
    from scipy.interpolate import PchipInterpolator
    from dataclasses import replace
    from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
    from matrix_kinetics.switched_continuation import SwitchedPathContinuation
    from acquire_oh_ch3oh_internal_fields import digest,save
    root=job/'output/CH_revdsd_Stanton_advanced_20261031';out=root/'LAM_pairs';out.mkdir(exist_ok=True)
    source=np.load(root/'LAM_spectra.npz');identity=digest(root/'plan.json')
    E=c['E'];de=E[1]-E[0];n=len(E)
    quad=np.ones(n);quad[1:-1:2]=4;quad[2:-1:2]=2;quad*=de/3
    if n%2!=1:raise ValueError('odd Simpson grid required')
    integration=quad[:,None]*np.exp(-(E-c['data']['origin'])[:,None]*c['beta'])
    base=c['table'][:,:2,:]@integration
    gaps=source['gaps_cm'];x=c['x'];grid=c['grid'];prob=c['probabilities'];scale=c['scale']
    gx_pure=grid(np.r_[x,0.],8)
    for index in range(shard,512,4):
        target=out/('pair_'+format(index,'04d')+'.npz')
        if target.exists():
            old=np.load(target)
            if str(old['plan_sha256'])!=identity:raise ValueError('preserved LAM pair source changed')
            continue
        pair=source['pair_indices'][index];energy=float(source['pair_energies_cm'][index])
        shift=gaps[:,0,pair[0]]+gaps[:,1,pair[1]]-energy
        if index==0:
            thermal=base.copy()
        else:
            thermal=np.empty_like(base)
            for j in range(len(c['A'])):
                values=c['values'][:,j]+shift
                floor=max(float(values[0]),float(values[-1]),c['data']['origin'])
                p=prob(gx_pure,PchipInterpolator(x,values)(gx_pure),E,scale);p[E<=floor]=0.
                thermal[j,0]=p@integration
                if c['core_valid'][j]:
                    path=replace(c['path'],adiabatic_potential_cm=values)
                    core=ActionEquivalentEckartCore(float(c['A'][j]),float(c['B'][j]),float(c['C'][j]))
                    joined=SwitchedPathContinuation(path,core)
                    gx=grid(np.r_[x,0.,-np.array(joined.windows[0]),joined.windows[1]],8)
                    p=prob(gx,joined.potential(gx),E,scale);p[E<=floor]=0.
                    thermal[j,1]=p@integration
                else:thermal[j,1]=thermal[j,0]
        temporary=target.with_suffix('.tmp')
        with temporary.open('wb') as f:np.savez_compressed(f,thermal=thermal,pair=pair,energy_cm=energy,plan_sha256=np.array(identity))
        temporary.replace(target)
        if index%32==shard:print('LAM shard',shard,'pair',index,'/',512,flush=True)
    save(root/('worker_'+str(shard)+'.json'),dict(completed=True,pairs=128,plan_sha256=identity))


def collect(job):
    c=context(job)
    import numpy as np
    from scipy.integrate import simpson
    from acquire_oh_ch3oh_internal_fields import save,digest
    root=job/'output/CH_revdsd_Stanton_advanced_20261031'
    source=np.load(root/'LAM_spectra.npz');Q=source['full_LAM_partition'];beta=c['beta']
    base=simpson(c['table'][:,:2,:]*np.exp(-beta[:,None,None,None]*(c['E']-c['data']['origin'])[None,None,None,:]),x=c['E'],axis=-1).transpose(1,2,0)
    total=base*Q[None,None,:];data=dict(c['data'],extra_spectral_sectors=[])
    original=c['assemble'](c['data'],c['E'],c['table'][:,:2,:],save_spectra=False)
    replay=c['assemble'](data,c['E'],c['table'][:,:2,:],save_spectra=False,thermal_integrals=total)
    if max(abs(np.asarray(replay['rates'])/np.asarray(original['rates'])-1).ravel())>1e-10:raise ValueError('stationary-LAM canonical convolution identity failed')
    rows=[];identity=digest(root/'plan.json')
    for i in range(512):
        target=root/'LAM_pairs'/('pair_'+format(i,'04d')+'.npz')
        if not target.exists():raise RuntimeError('LAM pair checkpoint missing: '+str(i))
        pair=np.load(target)
        if str(pair['plan_sha256'])!=identity:raise ValueError('LAM checkpoint source mismatch')
        total+=(pair['thermal']-base)*np.exp(-beta*float(pair['energy_cm']))[None,None,:]
        if i+1 in (32,64,128,256,512):
            if np.any(total<0):raise ValueError('positive periodic thermal sum failed')
            answer=c['assemble'](data,c['E'],c['table'][:,:2,:],save_spectra=False,thermal_integrals=total)
            row=dict(pairs=i+1,rates=answer['rates'],relative_change=np.asarray(answer['rates'])/np.asarray(original['rates'])-1,
                WL_relative_standard_error=answer['WL_relative_standard_error'],tail_fraction=answer['tail_fraction'])
            rows.append(row);print('LAM prefix',i+1,row['rates'],flush=True)
    np.savez_compressed(root/'LAM_thermal.npz',thermal=total,baseline_thermal=base,full_LAM_partition=Q)
    plan=json.loads((root/'plan.json').read_text())
    save(root/'LAM_rates.json',dict(temperatures_K=c['T'],names=['SCT','SCTST+SCT'],reference_rates=original['rates'],
        controls=rows,final_rates=rows[-1]['rates'],last_prefix_relative_change=np.asarray(rows[-1]['rates'])/np.asarray(rows[-2]['rates'])-1,
        stationary_convolution_replay_relative_change=np.asarray(replay['rates'])/np.asarray(original['rates'])-1,
        plan=plan,new_electronic_points=0,new_DVR_source_angles=0,
        state_policy='512 path-dependent ordered DVR pairs; all other pairs keep the saddle convolution',
        absolute_molecular_accuracy_qualified=False))


def tails(job, path_LAM=False):
    c=context(job)
    import numpy as np
    from scipy.integrate import simpson
    from matrix_trinity.positive_gap_tail import relaxed_matched_tail_factors
    from matrix_trinity.statistical_partition import matched_occupation_partition
    from acquire_oh_ch3oh_internal_fields import save
    import pickle
    root=job/'output/CH_revdsd_Stanton_advanced_20261031';root.mkdir(exist_ok=True)
    beta=c['beta'];d=c['data'];states=d['states'];model=d['model']
    matched=matched_occupation_partition(model,inverse_temperatures=beta,max_total_quanta=d['maximum'])
    lookup={tuple(s):i for i,s in enumerate(states)};ids=[lookup[tuple(a)] for a in matched['tail_anchor_states']]
    harmonic=c['pack']['records'][c['pack']['center']]['frequencies']
    thermal=simpson(c['table'][:,:2,:]*np.exp(-beta[:,None,None,None]*(c['E']-d['origin'])[None,None,None,:]),x=c['E'],axis=-1).transpose(1,2,0)
    if path_LAM:
        thermal=np.load(root/'LAM_thermal.npz')['thermal']
        d=dict(d,extra_spectral_sectors=[])
    original=c['assemble'](d,c['E'],c['table'][:,:2,:],save_spectra=False,thermal_integrals=thermal)
    finite=np.einsum('ls,smt->lmt',d['weights'],thermal)
    finite_mean=finite.mean(axis=0)
    prefactor=np.asarray(original['rates'])*(1-np.asarray(original['tail_fraction']))/finite_mean
    oldf=[]
    for row in matched['tail_frequencies_cm']:
        g=row[np.isfinite(row)];oldf.append(np.expm1(-np.log(-np.expm1(-beta[:,None]*g)).sum(axis=1)))
    oldf=np.asarray(oldf);old_tail=np.einsum('amt,at->mt',thermal[ids],oldf)
    if max(abs((finite_mean+old_tail)*prefactor/np.asarray(original['rates'])-1).ravel())>1e-10:
        raise ValueError('shared harmonic cone replay failed')
    methroot=job/'electronic_reference/revDSD_jun_cc_pVTZ/methanol/native_anharmonic_field'
    meth=pickle.loads((methroot/'HDC_model.pickle').read_bytes());mf=np.load(methroot/'field.npz')
    mm=matched_occupation_partition(meth,inverse_temperatures=beta,max_total_quanta=6,max_partition_states=150000)
    ma=meth.energies(mm['tail_anchor_states'])
    mz=np.asarray(json.loads((job/'output/revdsd_rate_sectors/methanol/statistics.json').read_text())['complete_log_partition'])
    rows=[]
    for form in ('exponential','gaussian'):
        for width in (1.,2.,4.):
            a=relaxed_matched_tail_factors(matched,harmonic,inverse_temperatures=beta,form=form,width_quanta=width)
            new_tail=np.einsum('amt,at->mt',thermal[ids],a['residual_products'])
            ma_alt=relaxed_matched_tail_factors(mm,mf['frequencies_cm'],inverse_temperatures=beta,form=form,width_quanta=width)
            old_mf=[]
            for row in mm['tail_frequencies_cm']:
                g=row[np.isfinite(row)];old_mf.append(np.expm1(-np.log(-np.expm1(-beta[:,None]*g)).sum(axis=1)))
            delta_m=np.einsum('at,at->t',np.exp(-beta[None,:]*ma[:,None]-mz[None,:]),ma_alt['residual_products']-np.asarray(old_mf))
            if np.any(delta_m<=-1):raise ValueError('reactant completion partition positivity failed')
            replicas=(finite+new_tail[None,:,:])*prefactor[None,:,:]/(1+delta_m)[None,None,:]
            rates=replicas.mean(axis=0)
            rows.append(dict(form=form,width_quanta=width,rates=rates,relative_change=rates/np.asarray(original['rates'])-1,
                TS_tail_fraction=new_tail/(finite_mean+new_tail),reactant_partition_relative_change=delta_m,
                WL_relative_standard_error=replicas.std(axis=0,ddof=1)/np.sqrt(len(replicas))/rates,
                TS_partition_bound=a['maximum_single_ladder_relative_omitted_bound'],
                reactant_partition_bound=ma_alt['maximum_single_ladder_relative_omitted_bound']))
            np.savez_compressed(root/('tail_factors_'+form+'_w'+format(width,'g')+'.npz'),residual_products=a['residual_products'],reactant_change=delta_m)
    save(root/('positive_tail_path_LAM_rates.json' if path_LAM else 'positive_tail_rates.json'),dict(temperatures_K=c['T'],names=['SCT','SCTST+SCT'],reference_rates=original['rates'],controls=rows,
        LAM_policy='512 path-dependent periodic pairs' if path_LAM else 'saddle periodic convolution',
        formulas='gap(j)=omega+(g_boundary-omega)*exp(-((j-1)/width)^p), p=1 or 2',
        finite_occupation_energies_changed=False,boundary_first_gaps_changed=False,
        asymptotic_gap_scale='positive local harmonic frequencies; a completion model, not a dissociation spectrum',
        physical_spectral_accuracy_qualified=False,new_electronic_points=0))
    print('POSITIVE TAIL CONTROLS',[(r['form'],r['width_quanta'],r['relative_change'][1]) for r in rows],flush=True)


def validate(job):
    """Resolve one excited pair with the full shared SAM/rotation convolution."""
    c=context(job)
    import numpy as np
    from scipy.interpolate import PchipInterpolator
    from dataclasses import replace
    from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
    from matrix_kinetics.switched_continuation import SwitchedPathContinuation
    from acquire_oh_ch3oh_internal_fields import save
    root=job/'output/CH_revdsd_Stanton_advanced_20261031'
    src=np.load(root/'LAM_spectra.npz');pair=src['pair_indices'][1];gap=float(src['pair_energies_cm'][1])
    shift=src['gaps_cm'][:,0,pair[0]]+src['gaps_cm'][:,1,pair[1]]-gap
    E=c['E'];x=c['x'];table=np.zeros_like(c['table'][:,:2,:]);prob=c['probabilities'];grid=c['grid']
    for j in range(len(c['A'])):
        values=c['values'][:,j]+shift;floor=max(float(values[0]),float(values[-1]),c['data']['origin'])
        gx=grid(np.r_[x,0.],8)
        table[j,0]=prob(gx,PchipInterpolator(x,values)(gx),E,c['scale']);table[j,0,E<=floor]=0.
        if c['core_valid'][j]:
            path=replace(c['path'],adiabatic_potential_cm=values)
            core=ActionEquivalentEckartCore(float(c['A'][j]),float(c['B'][j]),float(c['C'][j]))
            joined=SwitchedPathContinuation(path,core);gx=grid(np.r_[x,0.,-np.array(joined.windows[0]),joined.windows[1]],8)
            table[j,1]=prob(gx,joined.potential(gx),E,c['scale']);table[j,1,E<=floor]=0.
        else:table[j,1]=table[j,0]
    extra=[dict(label='single excited periodic pair',energies_cm=np.array([gap]),weights=np.ones(1))]
    data=dict(c['data'],extra_spectral_sectors=extra,output_directory=root/'excited_pair_microcanonical')
    answer=c['assemble'](data,E,table,save_spectra=True)
    checkpoint=np.load(root/'LAM_pairs/pair_0001.npz')['thermal']*np.exp(-c['beta']*gap)[None,None,:]
    replay=c['assemble'](dict(data,extra_spectral_sectors=[]),E,table,save_spectra=False,thermal_integrals=checkpoint)
    difference=np.asarray(replay['rates'])/np.asarray(answer['rates'])-1
    if np.max(abs(difference))>1e-10:raise ValueError('excited-pair checkpoint thermal replay failed')
    if np.max(abs(answer['microcanonical_canonical_relative_difference']))>.005:
        raise ValueError('excited-pair microcanonical rotation control failed')
    save(root/'excited_pair_validation.json',dict(pair=pair,excitation_cm=gap,
        rates=answer['rates'],microcanonical_rates=answer['convolved_microcanonical_rates'],
        microcanonical_canonical_relative_difference=answer['microcanonical_canonical_relative_difference'],
        checkpoint_replay_relative_difference=difference,temperatures_K=c['T'],
        all_SAM_states=136,positive_matched_reservoirs=True,quantum_rotation_convolved=True,
        additional_multiplicity=False,new_electronic_points=0))
    print('EXCITED PAIR VALIDATION',answer['microcanonical_canonical_relative_difference'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True)
    p.add_argument('--mode',choices=['prepare','worker','collect','tails','tails_path','validate'],required=True);p.add_argument('--shard',type=int,default=0)
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.job)
    elif a.mode=='worker':worker(a.job,a.shard)
    elif a.mode=='collect':collect(a.job)
    elif a.mode=='validate':validate(a.job)
    else:tails(a.job,path_LAM=a.mode=='tails_path')
