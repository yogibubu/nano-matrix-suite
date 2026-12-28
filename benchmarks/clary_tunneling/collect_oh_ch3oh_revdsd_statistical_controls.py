"""Report acquired-data statistical extensions without combining error sources."""
from pathlib import Path
import argparse
import csv
import json
import socket


def run(job):
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    import numpy as np
    from acquire_oh_ch3oh_internal_fields import save,digest
    root=job/'output/CH_revdsd_Stanton_advanced_20261031'
    previous=job/'output/CH_revdsd_Stanton_continuation_v2'
    def load(path):return json.loads(path.read_text())
    baseline=load(previous/'final_rates.json');coords=load(previous/'coordinate_choice_rates.json')
    lam=load(root/'LAM_rates.json');tails=load(root/'positive_tail_path_LAM_rates.json')
    check=load(root/'excited_pair_validation.json')
    from extend_oh_ch3oh_revdsd_statistical_rates import context
    c=context(job)
    thermal=np.load(root/'LAM_thermal.npz')['thermal'].copy();thermal[~c['core_valid']]=0.
    retained=c['assemble'](dict(c['data'],extra_spectral_sectors=[],keep=c['core_valid']),
        c['E'],c['table'][:,:2,:],save_spectra=False,thermal_integrals=thermal)
    SCT_only_fraction=1-np.asarray(retained['rates'])/np.asarray(lam['final_rates'])
    T=np.asarray(lam['temperatures_K']);hybrid=np.asarray(lam['final_rates'])[1];i298=int(np.flatnonzero(T==298)[0])
    budget=[]
    def add(label,kind,change,reference):
        a=np.asarray(change)
        budget.append(dict(contribution=label,kind=kind,relative_change=a,
            change_at_298K_percent=float(100*a[i298]),largest_absolute_percent=float(100*max(abs(a))),
            comparison_reference=reference))
    for label,key,kind in (
        ('Spatial and energy integration','joint_spatial_energy_refinement','numerical'),
        ('Trajectory interpolation degree','geometric_interpolation_degree','numerical representation'),
        ('Local derivative curvature','local_derivative_curvature_sensitivity','model'),
        ('Switch limits 0.08/0.75','switch_08_75','model'),
        ('Occupation shell one','occupation_shell_1','model')):
        add(label,kind,baseline['controls'][key]['relative_change'],'common saddle-excitation baseline')
    add('Wang-Landau standard error','sampling',np.asarray(baseline['WL_relative_standard_error'])[1],'common saddle-excitation baseline; one standard error')
    add('Canonical/microcanonical assembly','numerical',np.asarray(baseline['microcanonical_canonical_relative_difference'])[1],'common saddle-excitation baseline')
    for row in coords['rows']:
        if row['choice'] in ('linear_R','cos_A'):
            add('Coordinate '+row['choice'],'model',row['relative_rate_change'],'common saddle-excitation baseline')
    add('Following excited periodic levels','model',np.asarray(lam['final_rates'])[1]/np.asarray(lam['reference_rates'])[1]-1,'saddle-excitation baseline')
    add('512 versus 256 periodic pairs','numerical',np.asarray(lam['last_prefix_relative_change'])[1],'path-dependent periodic calculation')
    for row in tails['controls']:
        add('Positive '+row['form']+' width '+format(row['width_quanta'],'g'),'model',np.asarray(row['relative_change'])[1],'path-dependent periodic calculation; harmonic reservoirs')
    if max(abs(np.asarray(lam['last_prefix_relative_change'])[1]))>.005:
        raise ValueError('Declared hybrid periodic-prefix control failed')
    output=dict(temperatures_K=T,units='cm3 molecule^-1 s^-1 per reference saddle',
        selected_SCT=np.asarray(lam['final_rates'])[0],selected_SCTST_plus_SCT=hybrid,
        retained_local_SCTST=np.asarray(baseline['rates'])[2],
        excited_LAM_relative_change=np.asarray(lam['final_rates'])/np.asarray(lam['reference_rates'])-1,
        SCT_only_channel_flux_fraction=SCT_only_fraction,
        budget=budget,selected_completion='disjoint positive last-gap harmonic reservoirs',
        completion_controls=tails['controls'],LAM_plan=lam['plan'],excited_pair_validation=check,
        statistical_choices_fitted_to_reference_rates=False,uncertainties_added_in_quadrature=False,
        finite_IRC_support=True,global_asymptotic_accuracy_qualified=False,
        common_reactant_threshold_in_shifted_channels=True,
        excited_LAM_reactive_B_C_and_mass='shared saddle SAM coefficients and ground-state mass',
        new_electronic_points=0,new_DVR_source_angles=0,
        provenance={str(p.resolve().relative_to(job.resolve())):digest(p) for p in (
            previous/'final_rates.json',previous/'coordinate_choice_rates.json',root/'LAM_rates.json',
            root/'positive_tail_path_LAM_rates.json',root/'excited_pair_validation.json',Path(__file__))})
    save(root/'statistical_controls.json',output)
    with (root/'statistical_controls.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['contribution','kind','change_at_298K_percent','largest_absolute_percent','comparison_reference'])
        for row in budget:w.writerow([row[k] for k in ('contribution','kind','change_at_298K_percent','largest_absolute_percent','comparison_reference')])
    with (root/'rates.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['T_K','SCT','retained_local_SCTST','SCTST_plus_SCT','exponential_w2','gaussian_w2'])
        alternatives=[np.asarray(next(r for r in tails['controls'] if r['form']==form and r['width_quanta']==2)['rates'])[1] for form in ('exponential','gaussian')]
        for i,t in enumerate(T):w.writerow([t,output['selected_SCT'][i],output['retained_local_SCTST'][i],hybrid[i],*[a[i] for a in alternatives]])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'serif','font.size':9,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.8),layout='constrained')
    axes[0].plot(T,100*output['excited_LAM_relative_change'][1],'-o',ms=3,color='#b2494e',label='SCTST + SCT')
    axes[0].plot(T,100*output['excited_LAM_relative_change'][0],'--s',ms=3,color='#297998',label='SCT')
    axes[0].set(xlabel='Temperature / K',ylabel='Rate change / %',title='(a) Following periodic excitations')
    for form,color in (('exponential','#4b8c74'),('gaussian','#9a6bad')):
        series=[np.asarray(r['relative_change'])[1]*100 for r in tails['controls'] if r['form']==form]
        axes[1].fill_between(T,np.min(series,axis=0),np.max(series,axis=0),alpha=.15,color=color)
        axes[1].plot(T,100*(alternatives[0 if form=='exponential' else 1]/hybrid-1),'-o',ms=3,color=color,label=form.capitalize())
    axes[1].set(xlabel='Temperature / K',ylabel='Rate change / %',title='(b) Positive occupation completions')
    for ax in axes:ax.axhline(0,color='.5',lw=.6);ax.legend(frameon=False);ax.grid(alpha=.15)
    for ext in ('pdf','png'):fig.savefig(root/('CH_statistical_controls.'+ext),dpi=220)
    plt.close(fig)
    print('HYBRID',hybrid.tolist(),flush=True)
    print('BUDGET',[(r['contribution'],r['change_at_298K_percent'],r['largest_absolute_percent']) for r in budget],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True,type=Path);run(p.parse_args().job)
