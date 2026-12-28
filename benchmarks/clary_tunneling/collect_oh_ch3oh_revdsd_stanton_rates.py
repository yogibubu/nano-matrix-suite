"""Freeze completed Stanton/revDSD finite-path coefficients and their controls."""
from pathlib import Path
import argparse
import csv
import json
import socket


def run(job):
    if socket.getfqdn() != 'oracle.sns.it': raise RuntimeError('Run numerical inspection on Oracle')
    import numpy as np
    from acquire_oh_ch3oh_internal_fields import save, digest
    root=job/'output/CH_revdsd_Stanton_continuation_v2'; folder=root/'shell_2'
    def load(name, parent=folder): return json.loads((parent/name).read_text())
    final=load('geometry_3_dx8_de2.5_microcanonical_rates.json')
    baseline=np.asarray(final['rates']); selected=baseline[1]
    controls={}
    sources={
        'joint_spatial_energy_refinement':folder/'geometry_3_dx4_de5_rates.json',
        'geometric_interpolation_degree':folder/'geometry_5_dx8_de2.5_rates.json',
        'local_derivative_curvature_sensitivity':folder/'derivative_dx8_de2.5_rates.json',
        'switch_08_75':folder/'geometry_3_dx8_de2.5_switch0.08_0.75_rates.json',
        'switch_12_85':folder/'geometry_3_dx8_de2.5_switch0.12_0.85_rates.json',
        'occupation_shell_1':root/'shell_1/geometry_3_dx8_de2.5_rates.json'}
    for key, source in sources.items():
        other=json.loads(source.read_text())
        controls[key]=dict(relative_change=np.asarray(other['rates'])[1]/selected-1,
            source_sha256=digest(source))
    probability_audit={}
    for source in (folder/'geometry_3_dx8_de2.5_probabilities.npz', folder/'geometry_5_dx8_de2.5_probabilities.npz',folder/'derivative_dx8_de2.5_probabilities.npz'):
        p=np.load(source)['probabilities']
        passed=bool(np.all(np.isfinite(p)) and p.min()>=0 and p.max()<=1 and np.all(p[:,:2,-1]==1.))
        probability_audit[source.stem]=dict(finite_and_bounded=passed, minimum=float(p.min()),maximum=float(p.max()))
        if not passed: raise ValueError('Transmission audit failed')
    prep=load('preparation.json',root)
    retained=json.loads((job/'output/CH_revdsd_stationary_flux/Stanton_ab_initio/admissible_shell_2/retained_rates.json').read_text())
    regression=baseline[2]/np.asarray(retained['rates'])[0]-1
    checks=dict(transmission_probabilities=all(a['finite_and_bounded'] for a in probability_audit.values()),
        integration_grid=max(abs(controls['joint_spatial_energy_refinement']['relative_change']))<.01,
        geometric_interpolation=max(abs(controls['geometric_interpolation_degree']['relative_change']))<.01,
        switch_windows=max(max(abs(controls[k]['relative_change'])) for k in ('switch_08_75','switch_12_85'))<.01,
        occupation_completion_sensitivity=max(abs(controls['occupation_shell_1']['relative_change']))<.1,
        WL_finite_measure=max(abs(np.asarray(final['WL_relative_difference'])[1]))<.01,
        WL_standard_error=max(np.asarray(final['WL_relative_standard_error'])[1])<.01,
        canonical_microcanonical=max(abs(np.asarray(final['microcanonical_canonical_relative_difference'])[1]))<.01,
        periodic_DVR_basis=max(r['first_ten_grid_change_cm'] for r in prep['LAM'])<.1,
        retained_SCTST_regression=max(abs(regression))<1e-6)
    checks={k:bool(v) for k,v in checks.items()}
    if not all(checks.values()): raise ValueError('Declared finite-model numerical controls failed: '+str(checks))
    final.update(calculation_completed=True,numerical_controls_passed=True,checks=checks,
        controls=controls,probability_audit=probability_audit,
        retained_SCTST_regression_relative_change=regression,
        selected_curvature='interpolating cubic mass-weighted acquired trajectory, projected onto the internal transverse bath; QFF cubic saddle limit',
        shared_mass_for_excited_channels=True,
        excited_LAM_policy='two TS DVR excitation measures convolved independently; their ground energies follow the finite IRC',
        global_asymptotic_certification=False,
        path_multiplicity_policy='one reference saddle; no additional mirror factor',
        variational_recrossing_factor=1.,
        uncertainty_interpretation='numerical controls and stated model sensitivities, not an experimental accuracy bound',
        source_files_sha256={str(p.relative_to(job)):digest(p) for p in sources.values()},
        collector_sha256=digest(__file__),driver_sha256=digest(job/'runtime/complete_oh_ch3oh_revdsd_stanton_rates.py'))
    save(root/'final_rates.json',final)
    tst=json.loads((job/'output/CH_revdsd_stationary_flux/Stanton_ab_initio/TST_rates.json').read_text())['anharmonic_TST_per_reference_saddle']
    with (root/'final_rates.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['T_K','anharmonic_TST','retained_local_SCTST','SCT','SCTST_plus_SCT','SCT_only_channel_flux_fraction'])
        for i,t in enumerate(final['temperatures_K']):
            w.writerow([t,tst[i],baseline[2,i],baseline[0,i],selected[i],final['SCT_only_channel_flux_fraction'][i]])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'serif','font.size':9,'axes.labelsize':10,'axes.titlesize':9,'legend.fontsize':8,'pdf.fonttype':42})
    T=np.asarray(final['temperatures_K']);fig,axes=plt.subplots(1,2,figsize=(7.0,2.9),layout='constrained')
    for values,label,color,style in [(tst,'Anharmonic TST','#777777',':'),(baseline[2],'Local SCTST (103 channels)','#363636','--'),
        (baseline[0],'SCT','#277DA8','-'),(selected,'SCTST + SCT','#C44E52','-')]:
        axes[0].semilogy(T,values,style,color=color,marker='o',ms=3,label=label,lw=1.5)
    axes[0].set(xlabel='Temperature / K',ylabel=r'$k$ / cm$^3$ molecule$^{-1}$ s$^{-1}$',title='(a) C–H rate coefficients')
    axes[0].legend(frameon=False);axes[0].grid(alpha=.15)
    for key,label,color in [('local_derivative_curvature_sensitivity','Derivative-based curvature','#D98E32'),
        ('occupation_shell_1','Occupation completion','#569870'),('geometric_interpolation_degree','Geometric interpolation','#277DA8'),
        ('joint_spatial_energy_refinement','Integration grid','#C44E52')]:
        axes[1].plot(T,100*np.asarray(controls[key]['relative_change']),'-o',color=color,ms=3,lw=1.3,label=label)
    axes[1].axhline(0,color='#555555',lw=.6);axes[1].set(xlabel='Temperature / K',ylabel='Change in hybrid rate / %',title='(b) Sensitivity of SCTST + SCT')
    axes[1].legend(frameon=False);axes[1].grid(alpha=.15)
    for extension in ('pdf','png'):fig.savefig(root/('CH_Stanton_revDSD_rates.'+extension),dpi=220)
    plt.close(fig)
    coordinate_rows=[]
    for choice in ('linear_mix','linear_R','morse_R','cos_A'):
        comparison=root/'coordinate_choices'/choice/'qualification.json'
        coefficients=folder/('geometry_3_dx8_de2.5_coordinates_'+choice+'_rates.json')
        if not comparison.exists() or not coefficients.exists():continue
        local=json.loads(comparison.read_text());other=json.loads(coefficients.read_text())
        ratio=np.asarray(other['rates'])[1]/selected-1
        coordinate_rows.append(dict(choice=choice,rate_coefficients=other['rates'][1],relative_rate_change=ratio,
            maximum_absolute_relative_rate_change=float(max(abs(ratio))),
            fields=local['rows'],SCT_only_channels=other['SCT_only_channels'],
            source_rate_sha256=digest(coefficients),source_coordinate_sha256=digest(comparison)))
    if len(coordinate_rows)==4:
        for row in coordinate_rows:
            if row['choice'] in ('linear_mix','morse_R') and row['maximum_absolute_relative_rate_change']>1e-7:
                raise ValueError('Paired coordinate-invariance control failed')
        save(root/'coordinate_choice_rates.json',dict(temperatures_K=T,reference_rates=selected,
            rows=coordinate_rows,new_electronic_points=0,new_DVR_angles=0,
            scope='physical primitive reparametrizations and linear mixtures on the same frozen periodic manifold; trajectory, transverse surfaces and two LAM definitions fixed',
            higher_order_metric_terms_retained=True,all_generated_quartic_entries_retained=True,
            finite_WL_measure='paired reuse on the same ordered physical harmonic states',
            distinct_alternative_primitive_sets_tested=False))
        with (root/'coordinate_choice_rates.csv').open('w') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(['T_K','reference',*[r['choice'] for r in coordinate_rows]])
            for i,t in enumerate(T):w.writerow([t,selected[i],*[r['rate_coefficients'][i] for r in coordinate_rows]])
        print('COORDINATE CONTROLS',{r['choice']:r['maximum_absolute_relative_rate_change'] for r in coordinate_rows},flush=True)
    print('COMPLETED',json.dumps(checks),flush=True)
    print('HYBRID',selected.tolist(),flush=True)
    print('MAXIMUM CONTROLS', {k:float(max(abs(v['relative_change']))) for k,v in controls.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);run(p.parse_args().job)
