"""Apply a bounded, low-anchor-preserving pair residual to the full WL trace.

The scientific owners are molecule-independent. This benchmark only loads
frozen inputs and compares fixed declared table/basis/transport controls.
No source PES, electronic, Hessian, IRC or new WL adaptation is requested.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import close_ethane_pair_kinetics as pair
from matrix_trinity.joint_spectral_tail import BoundedPairSpectralCorrection
from matrix_sentinel.occupation_regularization import radial_tangent_energies
from matrix_kinetics.spectral_replay import shift_canonical_channel_integrals
ROOT=pair.ROOT
OUT=ROOT/'docs/reports/ethane_pair_full_field_20261102'
FULL=ROOT/'docs/reports/ethane_full_occupation_20261102'


def replay(count,steps,levels,diagnostic_levels=None):
    pair.ref.guard();OUT.mkdir(exist_ok=True)
    diagnostic_levels=max(9,levels) if diagnostic_levels is None else diagnostic_levels
    if diagnostic_levels<levels:raise ValueError('every used table label must be qualified')
    raw=pair.track(count,steps,diagnostic_levels)
    correction=BoundedPairSpectralCorrection.from_spectrum((0,3),
        raw['occupation_labeled_energies_cm'][:levels,:levels],raw['uncoupled_levels_cm'][:,:levels])
    import propagate_ethane_full_occupation as production
    production.initialize_worker(256,4,.25,'full');w=production._W;d=w['d'];beta=w['beta']
    trace=np.load(FULL/'complete_kinetic_trace.npz');low=np.load(FULL/'control_exact-band_q256/thermal.npz')
    old=json.loads((FULL/'rates.json').read_text());old_rep=np.asarray(old['replica_rates'])
    flux=np.einsum('sl,smt->lmt',trace['weights_by_ladder'],trace['thermal'])+low['thermal'].sum(axis=0)[None]
    factor=old_rep[0]/flux[0]
    reproduction=float(np.max(abs(flux*factor/old_rep-1)))
    if reproduction>1e-10:raise ValueError('Archived complete molecular rates not reproduced')
    flux_new=np.zeros_like(flux);changes=[];margins=[];high_flux=np.zeros_like(flux);partition=[];spectral_rows=[]
    for states,thermal,weights in [(trace['states'],trace['thermal'],trace['weights_by_ladder']),
        (low['states'],low['thermal'],np.ones((len(low['states']),len(flux))))]:
        delta=correction.evaluate(states)
        endpoints=[]
        for k in (0,len(w['rows'])-1):
            r=w['rows'][k]
            endpoints.append(radial_tangent_energies(states,r['fundamentals_cm'],r['x_matrix_cm'],eta=.25)
                +d['values'][k,0]+w['delta']+w['levels'][k,0]-w['levels'][np.argmin(abs(w['x'])),0])
        endpoint=np.max(endpoints,axis=0)
        updated=shift_canonical_channel_integrals(thermal,delta,beta,
            endpoint_thresholds_cm=endpoint,fixed_floor_cm=d['R0'])
        flux_new+=np.einsum('sl,smt->lmt',weights,updated)
        exterior=np.any(states[:,[0,3]]>=levels,axis=1)
        high_flux+=np.einsum('sl,smt->lmt',weights*exterior[:,None],updated)
        energy=radial_tangent_energies(states,d['model'].fundamentals_cm,d['model'].x_matrix_cm,eta=.25)
        partition.append(np.einsum('sl,st->lt',weights,np.exp(-beta[None,:]*(energy+delta)[:,None])))
        spectral_rows.append((energy+delta,weights))
        changes.extend([float(delta.min()),float(delta.max())]);margins.append(float(np.min(np.minimum(endpoint,endpoint+delta)-d['R0'])))
    rep=flux_new*factor;rates=rep.mean(axis=0);baseline=old_rep.mean(axis=0)
    diff=rep-old_rep
    minorant=.5*(d['model'].fundamentals_cm-np.diag(d['model'].x_matrix_cm))
    bound=correction.minimum_linear_bound(minorant)
    if bound<-1e-8:raise ValueError('Corrected full energy lacks the nonnegative certified linear bound')
    sources=[FULL/'complete_kinetic_trace.npz',FULL/'control_exact-band_q256/thermal.npz',FULL/'rates.json',
        ROOT/'packages/matrix-trinity/src/matrix_trinity/joint_spectral_tail.py',
        ROOT/'packages/matrix-kinetics/src/matrix_kinetics/spectral_replay.py',
        pair.OUT/(f'tracking_M{count}_S{steps}'+(''if diagnostic_levels==9 else f'_D{diagnostic_levels}')+'.npz')]
    result=dict(temperatures_K=d['T'],methods=old['methods'],units=old['units'],rates=rates,
        baseline_rates=baseline,replica_rates=rep,relative_change=rates/baseline-1,
        paired_change_standard_error_relative=diff.std(axis=0,ddof=1)/np.sqrt(len(rep))/baseline,
        full_field_mixed_pairs=171,full_field_modes=19,reactant_model_unchanged=True,
        new_PES_calls=0,new_WL_adaptation=False,sampled_states=len(trace['states']),exact_low_states=len(low['states']),
        minimum_fixed_floor_margin_cm=min(margins),baseline_reproduction_relative_error=reproduction,
        minimum_full_energy_linear_bound_cm=bound,residual_bounds_cm=[float(correction.residual_cm.min()),float(correction.residual_cm.max())],
        applied_residual_range_cm=[min(changes),max(changes)],
        rate_fraction_outside_pair_table=high_flux.mean(axis=0)/flux_new.mean(axis=0),
        corrected_partition_by_ladder=sum(partition),
        minimum_selected_state_overlap=float(raw['minimum_selected_overlap']),
        pair_modes=[1,4],table_levels=levels,modal_basis=count,initial_transport_steps=steps,
        physical_model='full acquired coercive occupation field plus bounded pair residual; rigid channel spectral shift at every path position and local core; unchanged mass/slopes/LAM/rotation/reactant',
        interpretation='exact replay for the declared rigid-shift transport model; variation of the higher-order pair residual along the physical IRC is not independently known',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in sources})
    diagnostic=json.loads((FULL/'eta_0p25/diagnostics.json').read_text())
    result['statistical_energy_tail_upper_bound']=np.asarray(diagnostic['energy_tail_upper_bound'])*np.exp(-beta*correction.residual_cm.min())
    label=f'full_M{count}_S{steps}_N{levels}'
    if diagnostic_levels!=max(9,levels):label+=f'_D{diagnostic_levels}'
    result['diagnostic_levels']=diagnostic_levels
    bins=np.linspace(min(0.,float(correction.residual_cm.min())),45000.+max(0.,float(correction.residual_cm.max())),322)
    counts=sum(np.array([np.histogram(e,bins=bins,weights=weights[:,k])[0]for k in range(len(flux))])for e,weights in spectral_rows)
    np.savez_compressed(OUT/(label+'_statistical_spectra.npz'),energy_bin_edges_cm=bins,
        counts_by_ladder=counts,density_per_cm=counts/np.diff(bins)[None,:],
        number_of_states_by_ladder=np.cumsum(counts,axis=1),
        partition_by_ladder=sum(partition),temperatures_K=d['T'])
    pair.ref.save(OUT/(label+'.json'),result)
    print('FULL_RATE_CHANGE_PERCENT',count,steps,levels,100*result['relative_change'],flush=True)
    print('EXTERIOR_RATE_FRACTION',100*result['rate_fraction_outside_pair_table'],flush=True)
    print('FLOOR_MARGIN',result['minimum_fixed_floor_margin_cm'],flush=True)

def summarize():
    pair.ref.guard()
    from matrix_kinetics.molecular_qualification import run_molecular_qualification
    names=['full_M24_S16_N10','full_M24_S16_N9_D10','full_M20_S16_N10','full_M24_S32_N10','full_M24_S16_N9','full_M24_S16_N8_D10']
    records={n:json.loads((OUT/(n+'.json')).read_text())for n in names};chosen=records[names[0]]
    fit=json.loads((pair.ref.OUT/'fit.json').read_text())['profiles'][0]
    metric=float(np.load(pair.ref.OUT/'pair_1_4_M24.npz')['minimum_metric_cm'])
    request=dict(schema='matrix.kinetics.spectral_qualification_request.v1',
        rates=chosen['rates'],temperatures_K=chosen['temperatures_K'],units=chosen['units'],physical_model=chosen['physical_model'],
        thresholds=dict(fit_error_cm=10.,minimum_state_overlap=.90,relative_rate_change=.01),
        evidence=dict(fitted_domain_lower_well_free=fit['no_lower_remote_well_in_scan'],maximum_reserved_fit_error_cm=fit['maximum_held_out_error_cm'],minimum_metric_eigenvalue_cm=metric,
            minimum_selected_state_overlap=chosen['minimum_selected_state_overlap'],
            minimum_full_energy_linear_bound_cm=chosen['minimum_full_energy_linear_bound_cm']),
        rate_controls=dict(table=records[names[1]]['rates'],basis=records[names[2]]['rates'],state_transport=records[names[3]]['rates'],
            state_cohort=dict(candidate_rates=records[names[4]]['rates'],reference_rates=records[names[1]]['rates'])),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in [
            Path(__file__),ROOT/'packages/matrix-kinetics/src/matrix_kinetics/molecular_qualification.py',
            pair.ref.OUT/'fit.json',*[OUT/(n+'.json')for n in names]]})
    report=run_molecular_qualification(request)
    pair.ref.save(OUT/'qualification_request.json',request);pair.ref.save(OUT/'qualification.json',report)
    result=dict(temperatures_K=chosen['temperatures_K'],methods=chosen['methods'],units=chosen['units'],
        baseline_rates=chosen['baseline_rates'],corrected_rates=chosen['rates'],relative_change=chosen['relative_change'],
        table_sequence={n:records[n]['relative_change']for n in [names[5],names[1],names[0]]},
        paired_change_standard_error_relative=chosen['paired_change_standard_error_relative'],
        numerical_controls=report['rate_control_maxima'],qualified=report['qualified'],
        minimum_fixed_floor_margin_cm=chosen['minimum_fixed_floor_margin_cm'],
        physical_model=chosen['physical_model'],interpretation=chosen['interpretation'],
        rate_fraction_outside_pair_table=chosen['rate_fraction_outside_pair_table'],
        new_PES_calls=0,full_field_mixed_pairs=171,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in [OUT/'qualification.json',OUT/'qualification_request.json']})
    pair.ref.save(OUT/'summary.json',result)
    print('QUALIFICATION',report['qualified'],report['rate_control_maxima'],flush=True)
    if not report['qualified']:raise ValueError('Spectral rate model not promoted: one or more qualification gates failed')


def figure():
    pair.ref.guard()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r=json.loads((OUT/'summary.json').read_text());t=np.array(r['temperatures_K'])
    with plt.rc_context({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42}):
        fig,ax=plt.subplots(1,2,figsize=(7.2,3.1),layout='constrained')
        for name,label,color in [('full_M24_S16_N8_D10','8 levels','#999999'),('full_M24_S16_N9_D10','9 levels','#cb8351'),('full_M24_S16_N10','10 levels','#176b90')]:
            d=json.loads((OUT/(name+'.json')).read_text())
            ax[0].plot(t,100*np.array(d['relative_change'])[1],'o-',label=label,color=color,ms=3)
        ax[0].set(xlabel='Temperature / K',ylabel='Hybrid rate change / %',title='(a) Complete 19-mode field')
        ax[0].legend(frameon=False,fontsize=8)
        names=['Table','Modal basis','Transport step','State cohort']
        values=[100*r['numerical_controls'][k]for k in ['table','basis','state_transport','state_cohort']]
        ax[1].barh(names,values,color=['#cb8351','#176b90','#76808c','#6f9180'])
        ax[1].set(xlabel='Maximum rate change / %',title='(b) Numerical controls')
        ax[1].set_xlim(0,max(values)*1.4)
        for i,v in enumerate(values):ax[1].text(v+.001,i,f'{v:.3f}%',va='center',fontsize=8)
        fig.savefig(OUT/'full_field_pair_validation.pdf');fig.savefig(OUT/'full_field_pair_validation.png',dpi=180)
        plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=24);p.add_argument('--steps',type=int,default=16);p.add_argument('--levels',type=int,default=10);p.add_argument('--diagnostic-levels',type=int);p.add_argument('--summarize',action='store_true');p.add_argument('--figure',action='store_true');a=p.parse_args()
    if a.figure:figure()
    elif a.summarize:summarize()
    else:replay(a.count,a.steps,a.levels,a.diagnostic_levels)
