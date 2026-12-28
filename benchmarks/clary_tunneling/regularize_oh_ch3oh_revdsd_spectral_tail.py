"""Replace frozen occupation gaps by acquired-QFF diagonal DVR spectra.

Only analytic functions of the acquired derivatives are evaluated. No
electronic code, geometry acquisition or new angular grid is available.
"""
from pathlib import Path
import argparse
import json
import pickle
import socket


def context(job):
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    from extend_oh_ch3oh_revdsd_statistical_rates import context as previous
    c=previous(job)
    import matrix_dvr
    import sys
    matrix_dvr.__path__.insert(0,str(job/'runtime/advanced_owner/matrix_dvr'))
    # The frozen assembler imports its archived DVR owner during setup.
    # Load this task's owner in this isolated process, without editing it.
    sys.modules.pop('matrix_dvr.regularized_modes',None)
    return c


def source_models(job,c):
    import numpy as np
    f=c['pack']['nf'].field;s=np.flatnonzero(f.signed_frequencies_cm>0)
    root=job/'electronic_reference/revDSD_jun_cc_pVTZ/methanol/native_anharmonic_field'
    meth=pickle.loads((root/'HDC_model.pickle').read_bytes());field=np.load(root/'field.npz')
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field
    native=SonicVPT2Input(field['hessian'],field['cubic'],field['quartic'],
        field['G'],field['G1'],field['G2'],float(field['scalar']),'semidiagonal_model')
    mw,_,mc,mq,mg1,mg2=_modalize_sonic_field(native);ii=np.arange(len(mw))
    return dict(TS=(c['data']['model'],f.signed_frequencies_cm[s],
        f.cubic_cm[s,s,s],f.quartic_cm[s,s,s,s],f.metric_first_cm[s,s,s],f.metric_second_cm[s,s,s,s]),
        methanol=(meth,mw,mc[ii,ii,ii],mq[ii,ii,ii,ii],mg1[ii,ii,ii],mg2[ii,ii,ii,ii]))


def prepare(job):
    c=context(job)
    import numpy as np
    from matrix_dvr.regularized_modes import regularized_mode_levels
    from matrix_trinity.spectral_tail import anchor_mode_spectra,matched_diagonal_quartic
    from acquire_oh_ch3oh_internal_fields import save
    root=job/'output/CH_revdsd_HDC_spectral_tail_20261031';root.mkdir(exist_ok=True)
    for name,(model,w,cubic,quartic,g1,g2) in source_models(job,c).items():
        matching=matched_diagonal_quartic(w,cubic,quartic,g1,g2,np.diag(model.x_matrix_cm))
        acquired_quartic=quartic.copy();quartic=matching['effective_quartic_cm']
        for radius in (2.5,3.,4.):
            path=root/(name+'_R'+format(radius,'g')+'.npz')
            if path.exists():continue
            raw=[];checked=[];rows=[]
            for i,(a,b,d) in enumerate(zip(w,cubic,quartic)):
                margin=a-3*b*b/(8*d) if d>0 else (a if d==0 and b==0 else -1.)
                policy='quartic-single-well' if margin>0 else 'protected-gaussian'
                values=[]
                for n,box in ((400,18.),(520,20.)):
                    r=regularized_mode_levels(float(a),float(b),float(d),max_quanta=64,
                        grid_points=n,half_width=box,model=policy,damping_radius=radius,wall_height_cm=0.,
                        metric_first_cm=float(g1[i]),metric_second_cm=float(g2[i]),metric_damping_radius=radius)
                    values.append(r['excitation_levels_cm'])
                raw.append(values[0]);checked.append(values[1]);rows.append(dict(mode=i,
                    policy=policy,frequency_cm=float(a),cubic_cm=float(b),quartic_cm=float(d),
                    acquired_quartic_cm=float(acquired_quartic[i]),slice_diagonal_x_cm=float(matching['slice_diagonal_x_cm'][i]),
                    full_HDC_diagonal_x_cm=float(model.x_matrix_cm[i,i]),
                    single_well_margin_cm=float(margin),metric_first_cm=float(g1[i]),metric_second_cm=float(g2[i]),
                    maximum_grid_change_cm=float(max(abs(values[0]-values[1]))),
                    maximum_outer_probability=float(max(r['outer_box_probability']))))
            low=anchor_mode_spectra(np.asarray(raw),model.fundamentals_cm,np.diag(model.x_matrix_cm))
            high=anchor_mode_spectra(np.asarray(checked),model.fundamentals_cm,np.diag(model.x_matrix_cm))
            change=float(max(abs(low['levels_cm']-high['levels_cm']).ravel()))
            if change>.1:raise ValueError('analytic-potential DVR grid control exceeds 0.1 cm-1')
            np.savez_compressed(path,raw_levels_cm=checked,levels_cm=high['levels_cm'],
                linear_shift_cm=high['linear_shift_cm'],overtone_offset_cm=high['overtone_offset_cm'])
            save(path.with_suffix('.json'),dict(case=name,radius=radius,rows=rows,
                anchored_grid_change_cm=change,first_three_occupation_levels_preserved=True,
                extra_wall_height_cm=0.,new_electronic_points=0,new_source_angles=0,
                metric='native positive quadratic diagonal metric or protected G/G1/G2 completion; p G(q) p / 2',
                kinetic_channel_policy='same anchor transmissions and ground-state SCT mass'))
            print('PREPARED',name,radius,'grid change',change,flush=True)


def assemble(job):
    c=context(job)
    import numpy as np
    from matrix_trinity.spectral_tail import spectral_matched_tail_factors
    from matrix_trinity.statistical_partition import matched_occupation_partition
    from acquire_oh_ch3oh_internal_fields import save
    root=job/'output/CH_revdsd_HDC_spectral_tail_20261031';advanced=job/'output/CH_revdsd_Stanton_advanced_20261031'
    beta=c['beta'];d=dict(c['data'],extra_spectral_sectors=[]);thermal=np.load(advanced/'LAM_thermal.npz')['thermal']
    original=c['assemble'](d,c['E'],c['table'][:,:2],save_spectra=False,thermal_integrals=thermal)
    matched=matched_occupation_partition(d['model'],inverse_temperatures=beta,max_total_quanta=2)
    lookup={tuple(s):i for i,s in enumerate(d['states'])};ids=[lookup[tuple(a)] for a in matched['tail_anchor_states']]
    finite=np.einsum('ls,smt->lmt',d['weights'],thermal);mean=finite.mean(axis=0)
    prefactor=np.asarray(original['rates'])*(1-np.asarray(original['tail_fraction']))/mean
    meth=source_models(job,c)['methanol'][0]
    mm=matched_occupation_partition(meth,inverse_temperatures=beta,max_total_quanta=6,max_partition_states=150000)
    ma=meth.energies(mm['tail_anchor_states'])
    mz=np.asarray(json.loads((job/'output/revdsd_rate_sectors/methanol/statistics.json').read_text())['complete_log_partition'])
    old=[]
    for gaps in mm['tail_frequencies_cm']:
        g=gaps[np.isfinite(gaps)];old.append(np.expm1(-np.log(-np.expm1(-beta[:,None]*g)).sum(axis=1)))
    controls=[]
    from scipy.integrate import simpson
    Qlam=np.load(advanced/'LAM_spectra.npz')['full_LAM_partition']
    local=simpson(c['table'][:,2,:,None]*np.exp(-(c['E']-d['origin'])[:,None]*beta),x=c['E'],axis=1)*Qlam
    frozen=simpson(c['table'][:,:2,:,None]*np.exp(-(c['E']-d['origin'])[:,None]*beta),x=c['E'],axis=2)*Qlam
    tst=np.exp(-beta[None,:]*(c['A'][:,None]-d['origin']))/beta[None,:]*Qlam
    for radius in (2.5,3.,4.):
        tslevels=np.load(root/('TS_R'+format(radius,'g')+'.npz'))['levels_cm']
        ml=np.load(root/('methanol_R'+format(radius,'g')+'.npz'))['levels_cm']
        numbers=np.arange(tslevels.shape[1]);population=np.exp(-float(beta.min())*tslevels)
        occupancy=(population*numbers).sum(axis=1)/population.sum(axis=1)
        pair=tuple(sorted(map(int,np.argsort(occupancy)[-2:])))
        tail=spectral_matched_tail_factors(d['model'],matched,tslevels,inverse_temperatures=beta,coupled_pair=pair)
        independent=spectral_matched_tail_factors(d['model'],matched,tslevels,inverse_temperatures=beta)
        mtail=spectral_matched_tail_factors(meth,mm,ml,inverse_temperatures=beta)
        new=np.einsum('amt,at->mt',thermal[ids],tail['residual_products'])
        delta=np.einsum('at,at->t',np.exp(-beta[None,:]*ma[:,None]-mz[None,:]),mtail['residual_products']-np.asarray(old))
        if np.any(delta<=-1):raise ValueError('reactant spectral partition is not positive')
        replicas=(finite+new[None])*prefactor[None]/(1+delta)[None,None,:]
        rates=replicas.mean(axis=0)
        row=dict(radius=radius,rates=rates,relative_change=rates/np.asarray(original['rates'])-1,
            TS_tail_fraction=new/(mean+new),reactant_partition_relative_change=delta,
            spectral_table_remainder=max(tail['maximum_relative_table_completion'],mtail['maximum_relative_table_completion']),
            dominant_coupled_pair=pair,pair_cross_cm=float(d['model'].x_matrix_cm[pair]),
            WL_relative_standard_error=replicas.std(axis=0,ddof=1)/np.sqrt(len(replicas))/rates)
        frozen_tail=np.einsum('amt,at->mt',frozen[ids],tail['residual_products'])
        frozen_finite=np.einsum('ls,smt->lmt',d['weights'],frozen).mean(axis=0)
        row['frozen_excited_LAM_rates']=(frozen_finite+frozen_tail)*prefactor/(1+delta)
        row['excited_LAM_relative_change']=rates/row['frozen_excited_LAM_rates']-1
        exact=(thermal.sum(axis=0)+new)*prefactor/(1+delta)
        row['finite_WL_enumeration_relative_difference']=rates/exact-1
        for label,integrals in (('retained_local_SCTST',local),('anharmonic_TST',tst)):
            finite_stat=np.einsum('ls,st->lt',d['weights'],integrals).mean(axis=0)
            reservoir=np.einsum('at,at->t',integrals[ids],tail['residual_products'])
            row[label]=(finite_stat+reservoir)*prefactor[1]/(1+delta)
        bad=~c['core_valid'];bad_finite=np.einsum('ls,smt->lmt',d['weights'][:,bad],thermal[bad]).mean(axis=0)
        bad_tail=np.einsum('amt,at->mt',thermal[np.asarray(ids)[bad[ids]]],tail['residual_products'][bad[ids]])
        row['SCT_only_channel_flux_fraction']=(bad_finite+bad_tail)/(mean+new)
        single_new=np.einsum('amt,at->mt',thermal[ids],independent['residual_products'])
        row['joint_pair_relative_change']=(mean+new)/(mean+single_new)-1
        shorter=spectral_matched_tail_factors(d['model'],matched,tslevels[:,:49],inverse_temperatures=beta,coupled_pair=pair)
        short_new=np.einsum('amt,at->mt',thermal[ids],shorter['residual_products'])
        row['levels_48_to_64_relative_change']=(mean+new)/(mean+short_new)-1
        np.savez_compressed(root/('factors_R'+format(radius,'g')+'.npz'),residual_products=tail['residual_products'],reactant_change=delta)
        controls.append(row);print('SPECTRAL RATES',radius,rates,'change',row['relative_change'][1],flush=True)
    save(root/'rates.json',dict(temperatures_K=c['T'],names=['SCT','SCTST+SCT'],reference_rates=original['rates'],controls=controls,
        low_field='same HDC n=0,1,2 energies and resonance-free ground',
        higher_diagonal_energies='variational DVR of effective one-mode potentials matched to full-field HDC diagonal X, with native metric jets',
        cone_couplings='anchor intermode shifts plus exact joint spectrum of the two most populated ladders; other added-quanta cross terms remain separable',
        electronic_points_added=0,occupation_damping_width_fitted=False))


def validate(job):
    c=context(job)
    import numpy as np
    from scipy.integrate import simpson
    from matrix_trinity.spectral_tail import spectral_matched_tail_factors
    from matrix_trinity.statistical_partition import matched_occupation_partition
    from matrix_rovib.statistical_convolution import convolve_discrete_measure
    from acquire_oh_ch3oh_internal_fields import save
    root=job/'output/CH_revdsd_HDC_spectral_tail_20261031';d=c['data'];beta=c['beta'];step=c['E'][1]-c['E'][0]
    L=np.load(root/'TS_R3.npz')['levels_cm'];matched=matched_occupation_partition(d['model'],inverse_temperatures=beta,max_total_quanta=2)
    tail=spectral_matched_tail_factors(d['model'],matched,L,inverse_temperatures=beta,coupled_pair=(0,1))
    anchors=np.asarray(matched['tail_anchor_states']);row=int(np.flatnonzero(anchors[:,0]==2)[0])
    channel=int(np.flatnonzero(np.all(d['states']==anchors[row],axis=1))[0]);base=c['table'][channel,1]
    extension=np.zeros_like(base)
    for group in tail['ladders'][row]:
        levels=group['levels_cm'];levels=levels[(levels>0)&(levels<=c['E'][-1]-d['origin'])]
        if len(levels):extension+=convolve_discrete_measure(base+extension,step,levels,np.ones(len(levels)),algorithm='positive_direct')[:len(base)]
    curve=extension;extra_factor=np.ones(len(beta))
    for sector in d['extra_spectral_sectors']:
        curve=convolve_discrete_measure(curve,step,sector['energies_cm'],sector['weights'],algorithm='positive_direct')
        extra_factor*=np.exp(-beta[:,None]*sector['energies_cm'])@sector['weights']
    curve=convolve_discrete_measure(curve,step,d['rotation_energy'],d['rotation_weights'],algorithm='positive_direct')
    rot=np.exp(-beta[:,None]*d['rotation_energy'])@d['rotation_weights']
    micro=simpson(curve[:,None]*np.exp(-np.arange(len(curve))[:,None]*step*beta),dx=step,axis=0)
    exact=simpson(base[:,None]*np.exp(-(c['E']-d['origin'])[:,None]*beta),dx=step,axis=0)*tail['residual_products'][row]*extra_factor*rot
    difference=micro/exact-1
    if max(abs(difference))>.005:raise ValueError('spectral tail convolution/Laplace control exceeds 0.5%')
    save(root/'spectral_convolution_validation.json',dict(anchor=anchors[row],temperatures_K=c['T'],
        microcanonical_canonical_relative_difference=difference,coupled_pair=(0,1),
        two_periodic_spectra_convolved=True,quantum_rotation_convolved=True,
        spectral_table_completion_bound=tail['maximum_relative_table_completion'],
        positive_convolution_owner='matrix_rovib.statistical_convolution.convolve_discrete_measure'))
    print('SPECTRAL CONVOLUTION CONTROL',difference,flush=True)


def report(job):
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    import numpy as np
    import csv
    from acquire_oh_ch3oh_internal_fields import save,digest
    root=job/'output/CH_revdsd_HDC_spectral_tail_20261031'
    data=json.loads((root/'rates.json').read_text());selected=data['controls'][1];T=np.asarray(data['temperatures_K'])
    validation=json.loads((root/'spectral_convolution_validation.json').read_text())
    rates=np.asarray(selected['rates']);grid=max(json.loads(p.read_text())['anchored_grid_change_cm'] for p in root.glob('*_R*.json'))
    deviations=[np.asarray(r['rates'])/rates-1 for r in data['controls']]
    c=context(job);advanced=job/'output/CH_revdsd_Stanton_advanced_20261031'
    packet=np.load(advanced/'LAM_thermal.npz');base=packet['baseline_thermal'];prefix=base*packet['full_LAM_partition'][None,None,:]
    for i in range(256):
        p=np.load(advanced/'LAM_pairs'/('pair_'+format(i,'04d')+'.npz'))
        prefix+=(p['thermal']-base)*np.exp(-c['beta']*float(p['energy_cm']))[None,None,:]
    from matrix_trinity.statistical_partition import matched_occupation_partition
    matched=matched_occupation_partition(c['data']['model'],inverse_temperatures=c['beta'],max_total_quanta=2)
    lookup={tuple(s):i for i,s in enumerate(c['data']['states'])};ids=[lookup[tuple(a)] for a in matched['tail_anchor_states']]
    factors=np.load(root/'factors_R3.npz')['residual_products'];mu=c['data']['weights'].mean(axis=0)
    def trace(thermal):return np.einsum('s,smt->mt',mu,thermal)+np.einsum('amt,at->mt',thermal[ids],factors)
    prefix_change=trace(packet['thermal'])/trace(prefix)-1
    from complete_oh_ch3oh_revdsd_stanton_rates import run as assemble_inputs
    from scipy.integrate import simpson
    coarse=assemble_inputs(job,'geometry_3',4,5.,2,return_inputs=True)
    if not np.array_equal(c['data']['weights'],coarse['data']['weights']):raise ValueError('paired numerical measure changed')
    coarse_thermal=simpson(coarse['table'][:,:2,:,None]*np.exp(-(coarse['E']-coarse['data']['origin'])[:,None]*c['beta']),x=coarse['E'],axis=2)*packet['full_LAM_partition']
    fine_thermal=base*packet['full_LAM_partition'][None,None,:]
    integration_change=trace(coarse_thermal)/trace(fine_thermal)-1
    summary=dict(temperatures_K=T,selected=selected,regularization_radius=3.,
        maximum_radius_relative_change=np.max(np.abs(deviations),axis=0),
        maximum_spectral_grid_change_cm=grid,convolution_validation=validation,
        periodic_pairs_256_to_512_relative_change=prefix_change,
        paired_spatial_energy_refinement_relative_change=integration_change,
        integration_control_LAM_policy='paired frozen saddle excitation spectrum; same spectral completion',
        new_electronic_points=0,new_source_angles=0,
        scope='spectroscopic completion of the acquired finite-path HDC model; not an independent global PES accuracy certificate',
        provenance={str(p.resolve().relative_to(job.resolve())):digest(p) for p in (
            root/'rates.json',root/'TS_R3.npz',root/'methanol_R3.npz',root/'spectral_convolution_validation.json',
            job/'runtime/advanced_owner/matrix_trinity/spectral_tail.py',
            job/'runtime/advanced_owner/matrix_dvr/regularized_modes.py',Path(__file__))})
    save(root/'qualification.json',summary)
    with (root/'rates.csv').open('w') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(['T_K','anharmonic_TST','retained_local_SCTST','SCT','SCTST_plus_SCT','constant_gap_reference'])
        for i,t in enumerate(T):writer.writerow([t,selected['anharmonic_TST'][i],selected['retained_local_SCTST'][i],*rates[:,i],data['reference_rates'][1][i]])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'serif','font.size':9,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.8),layout='constrained')
    L=np.load(root/'TS_R3.npz')['levels_cm'];n=np.arange(13);nu=L[0,1];X=(L[0,2]-2*nu)/2
    fixed=np.where(n<=2,nu*n+X*n*(n-1),L[0,2]+(nu+2*X)*(n-2))
    axes[0].plot(n,L[0,:13],'-o',ms=3,color='#297998',label='HDC-matched variational levels')
    axes[0].plot(n,fixed,'--',color='#ba7245',label='Constant boundary gap')
    axes[0].set(xlabel='Soft-mode occupation',ylabel='Excitation energy / cm$^{-1}$',title='(a) Diagonal spectral continuation')
    axes[1].semilogy(T,np.asarray(data['reference_rates'])[1],'--',color='#ba7245',label='Constant occupation gaps')
    axes[1].semilogy(T,rates[1],'-o',ms=3,color='#297998',label='Spectral completion')
    bounds=np.asarray([r['rates'][1] for r in data['controls']]);axes[1].fill_between(T,bounds.min(axis=0),bounds.max(axis=0),color='#297998',alpha=.18)
    axes[1].set(xlabel='Temperature / K',ylabel=r'$k$ / cm$^3$ molecule$^{-1}$ s$^{-1}$',title='(b) Hybrid rate coefficients')
    for ax in axes:ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=7)
    for ext in ('pdf','png'):fig.savefig(root/('CH_spectral_tail.'+ext),dpi=220)
    plt.close(fig)
    print('FINAL SPECTRAL HYBRID',rates[1],flush=True)
    print('MAX RADIUS CHANGE',summary['maximum_radius_relative_change'][1],flush=True)
    print('LAM CHANGE',selected['excited_LAM_relative_change'][1],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--mode',choices=['prepare','assemble','validate','report'],required=True)
    a=p.parse_args();{'prepare':prepare,'assemble':assemble,'validate':validate,'report':report}[a.mode](a.job)
