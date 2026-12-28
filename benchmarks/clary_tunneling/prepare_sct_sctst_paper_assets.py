"""Lightweight document assets from frozen results; no physical calculations."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
FIG=ROOT/'docs/papers/figures/sct_sctst'
TABLE=ROOT/'docs/papers/tables'
OUT=ROOT/'docs/reports/rate_sensitivity_summary_20261026'
def read(relative):return json.loads((ROOT/relative).read_text())
def run():
    for p in (FIG,TABLE,OUT):p.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','pdf.fonttype':42})
    fig=plt.figure(figsize=(7.5,4.7))
    ax=fig.add_axes([.09,.44,.86,.47]);x=np.linspace(-3.1,3.1,401)
    y=np.exp(-.34*x*x)+.05*np.tanh(x)**3
    ax.axvspan(-.88,.88,color='#f6d4b8',alpha=.65,zorder=0)
    ax.plot(x,y,color='#2166ac',lw=2.4)
    mask=abs(x)<=.88
    ax.plot(x[mask],1-.34*x[mask]**2+.05*x[mask]**3+.0578*x[mask]**4,color='#d95f02',lw=2.6)
    ax.annotate('SCT\nExtended adiabatic barrier\nand effective mass',xy=(-1.9,.26),xytext=(-2.8,1.05),
        fontsize=9,color='#174b7a',ha='left',arrowprops=dict(arrowstyle='->',color='#2166ac',lw=1.2))
    ax.annotate('SCTST\nLocal anharmonic couplings\nnear the saddle',xy=(.12,1.01),xytext=(1.15,1.04),
        fontsize=9,color='#a74a00',ha='left',arrowprops=dict(arrowstyle='->',color='#d95f02',lw=1.2))
    ax.set(xlim=(-3.15,3.15),ylim=(-.06,1.5),xlabel='Reaction-path coordinate (schematic)',ylabel='Adiabatic potential')
    ax.set_xticks([]);ax.set_yticks([]);ax.spines[['right','top']].set_visible(False)
    fig.text(.09,.945,'(a) Complementary information',weight='bold',fontsize=10)
    fig.text(.09,.31,'(b) Action partition of the spatial switch',weight='bold',fontsize=10)
    fig.text(.52,.235,'Third derivatives link path curvature and anharmonic coupling',ha='center',fontsize=9)
    fig.text(.52,.15,r'$\theta_{\mathrm{mix}}=\theta_{\mathrm{SCT}}+\theta_{\mathrm{core},W}-\theta_{\mathrm{common},W}+R_W$',
        ha='center',fontsize=14,bbox=dict(boxstyle='round,pad=.6',fc='#f3f4f4',ec='#777777',lw=.8))
    fig.text(.52,.045,'One spatial switch; consistent actions including nonlinear mixing',ha='center',fontsize=9)
    fig.savefig(FIG/'sct_sctst_complementarity.pdf',bbox_inches='tight')
    fig.savefig(FIG/'sct_sctst_complementarity.png',dpi=180,bbox_inches='tight');plt.close(fig)
    paths={
        'methane':'docs/reports/clary_applications_20261024/hch4_four_model_comparison/rates.json',
        'switch':'docs/reports/clary_applications_20261024/hch4_switch_controls.json',
        'TS':'docs/reports/clary_applications_20261024/hch4_TS_ablation_20261026/results.json',
        'ethane':'docs/reports/h_c2h6_kinetics_20261025/rates.json',
        'hierarchy':'docs/reports/h_c2h6_kinetics_20261025/full_pa_rate_comparison.json',
        'domain':'docs/reports/h_c2h6_kinetics_20261025/statistical_support_controls.json',
        'ethane_reactant':'docs/reports/h_c2h6_kinetics_20261025/reactant_DVPT_HDC_control_20261026/results.json',
        'ethane_complete':'docs/reports/ethane_full_occupation_20261102/rates.json',
        'ethane_pair':'docs/reports/ethane_full_occupation_20261102/strong_pair_sensitivity/sensitivity.json'}
    d={k:read(v) for k,v in paths.items()};T=[300.,500.,1000.]
    ids=[d['methane']['temperatures_K'].index(t) for t in T]
    swids=[d['switch']['temperatures_K'].index(t) for t in T]
    rows=[]
    def add(system,label,values,kind):rows.append(dict(system=system,label=label,percent=values,kind=kind))
    def take(v):return [100*v[i] for i in ids]
    add('Methane','Switch region, finite occupations',[100*max(abs(r[i]) for r in d['switch']['switch_relative_changes']) for i in swids],'absolute model variation')
    add('Methane','TS Wang--Landau standard error',take(d['methane']['WL_relative_standard_error'][3]),'statistical standard error; frozen reactant denominator')
    add('Methane','TS Wang--Landau/enumeration',take(d['methane']['WL_relative_difference'][3]),'signed numerical counting difference; frozen reactant denominator')
    q=d['TS']['finite_basis_comparisons'][-1]
    add('Methane','TS spectrum, fixed transmission',[100*max(abs(q['rate_constants'][label]['with_frozen_tail'][3][i]/d['methane']['rates'][3][i]-1) for label in ('DVPT2','GVPT2')) for i in ids],'absolute statistical-model variation')
    add('Methane','TS-tail fraction',take(d['methane']['infinite_occupation_tail_rate_fraction'][3]),'contribution fraction, not error')
    e=d['ethane']
    add('Ethane','Switch region',[100*max(abs(e['controls'][s]['relative_change'][i]) for s in ('switch_inner','switch_outer')) for i in ids],'absolute model variation')
    add('Ethane','Reduced derivatives',take(d['hierarchy']['pa_relative_error'][3]),'signed matched-model variation')
    add('Ethane','Reactant DVPT2/HDCPT2',[100*(d['ethane_reactant']['records'][-1]['rate_ratio_DVPT_over_HDC'][i]-1) for i in ids],'signed reactant energy-model variation')
    add('Ethane','Occupation boundary, two to one',take(d['domain']['cutoff_relative_change']),'signed completion-boundary variation')
    add('Ethane','Combined Wang--Landau standard error',take(e['combined_WL_RSE'][3]),'combined numerator and reactant statistical standard error')
    add('Ethane','Harmonic VTST',[100*(e['Gamma_harmonic'][i]-1) for i in ids],'signed variational-model variation')
    add('Ethane','TS-tail fraction',take(e['tail_fraction'][3]),'contribution fraction, not error')
    for row in rows:
        if row['system']=='Ethane':row['system']='Ethane: fixed-gap, fixed-torsion controls'
    complete=d['ethane_complete'];ci=[complete['temperatures_K'].index(t) for t in T]
    block='Ethane: complete coupled occupation model'
    add(block,'Combined Wang--Landau standard error',
        [100*np.hypot(complete['sampling_relative_standard_error'][1][i],complete['reactant_partition_relative_standard_error'][i]) for i in ci],
        'independent numerator and reactant standard errors combined in quadrature')
    add(block,'Above two total SAM quanta',[100*complete['tail_rate_fraction'][1][i] for i in ci],
        'coupled-field population contribution, not an extrapolation fraction')
    add(block,'Coupled versus fixed-gap statistics',[100*complete['coupled_vs_native_gap_rate_change'][i] for i in ci],
        'signed paired statistical-model change')
    for variant in d['ethane_pair']['variants']:
        label='negative' if variant['delta_X14_cm']<0 else 'positive'
        add(block,'Pair (1,4), '+label+' perturbation',
            [100*variant['relative_rate_change'][1][i] for i in ci],
            'signed coefficient stress on frozen occupation domain; not an error bound')
    result=dict(temperatures_K=T,transmission='SCTST+SCT',rows=rows,
        interpretation='One-at-a-time changes and statistical errors are distinct; no pooled uncertainty or rigorous bound.',
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths.values()})
    (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    with (OUT/'sensitivity_summary.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['system','check','kind',*T])
        for row in rows:w.writerow([row['system'],row['label'],row['kind'],*row['percent']])
    def fmt(x):
        if 0<=x<.001:return '$<0.001$'
        return f'${x:.2f}$' if abs(x)>=1 else f'${x:.3f}$'
    lines=[r'\begin{table}[htbp]',r'\centering\small',
        r'\caption{Hybrid-rate sensitivities and statistical precision in percent. Ethane statistical models are identified separately. Contribution fractions are not errors.}',
        r'\label{tab:ratesensitivities}',r'\begin{tabularx}{\linewidth}{Yrrr}\toprule',
        r'Check & 300 K & 500 K & 1000 K\\\midrule']
    last=None
    for row in rows:
        if row['system']!=last:
            if last is not None:lines.append(r'\midrule')
            lines.append(r'\multicolumn{4}{l}{\textit{'+row['system']+r'}}\\');last=row['system']
        lines.append(row['label']+' & '+' & '.join(map(fmt,row['percent']))+r'\\')
    lines.extend([r'\bottomrule\end{tabularx}',r'\end{table}'])
    (TABLE/'sct_sctst_rate_sensitivities.tex').write_text('\n'.join(lines)+'\n')
    print(json.dumps(rows,indent=2))
if __name__=='__main__':run()
