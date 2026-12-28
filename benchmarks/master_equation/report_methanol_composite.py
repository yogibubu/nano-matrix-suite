"""Tables and figures for unfitted UHF/ROHF composite methanol rates."""
from pathlib import Path
import argparse,csv,json,subprocess,sys


def run(root,out):
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise RuntimeError('verified Mac Studio required')
    for p in (root/'packages').glob('*/src'):sys.path.insert(0,str(p))
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matrix_kinetics.master_equation.xyzin import load_request
    from matrix_kinetics.master_equation.workflow import run_request
    out.mkdir(parents=True,exist_ok=True);source=root/'composite_barriers_20261104/results'
    results={};branch={}
    for ref in ['UHF','ROHF']:
        data=json.loads((source/(ref+'_rates.json')).read_text())
        results[ref]=[r for r in data['rows'] if r['pressure_Pa']==1e5]
        request=load_request(root/'composite_barriers_20261104'/ref/'molecular/output/master_equation/Stanton_adjusted_pressure/de6.25_E20000_a200.xyzin')
        request['temperatures_K']=[298.,393.];request['pressures_Pa']=[1e5]
        request['capture']['reactant_log_partition_per_cm3']=[0.,0.]
        request['execution'].update(workers=2,cpu_budget=2,threads_per_worker=1,
            checkpoint_directory=str(out/(ref+'_branching_checkpoints')))
        b=run_request(request);branch[ref]=[]
        for row in b['rows']:
            rates=row['rates_cm3_molecule_s'];fraction=rates['H2O+CH3O']/(rates['H2O+CH3O']+rates['H2O+CH2OH'])
            branch[ref].append(dict(temperature_K=row['temperature_K'],CH3O_fraction=fraction,
                flux_closure=row['flux_closure'],stationary_relative_residual=row['stationary_relative_residual']))
        original=next(r for r in results[ref] if r['temperature_K']==298.)['rates_cm3_molecule_s']
        replay=original['H2O+CH3O']/(original['H2O+CH3O']+original['H2O+CH2OH'])
        if abs(replay-branch[ref][0]['CH3O_fraction'])>1e-9:raise ValueError('branching normalization replay failed')
    rows=[]
    for u,r in zip(results['UHF'],results['ROHF']):
        if u['temperature_K']!=r['temperature_K']:raise ValueError('paired temperatures differ')
        T=u['temperature_K'];v=u['rates_cm3_molecule_s'];w=r['rates_cm3_molecule_s']
        total=v['H2O+CH2OH']+v['H2O+CH3O'];rt=w['H2O+CH2OH']+w['H2O+CH3O']
        dillon=6.67e-18*T*T*np.exp(140/T) if 210<=T<=351 else None
        zaczek=5.71e4/6.02214076e23*T**2.62*np.exp(343/T) if 210<=T<=1231 else None
        rows.append(dict(T_K=T,UHF_CH=v['H2O+CH2OH'],OH=v['H2O+CH3O'],UHF_total=total,
            ROHF_CH=w['H2O+CH2OH'],ROHF_total=rt,UHF_CH3O_fraction=v['H2O+CH3O']/total,
            Dillon=dillon,Zaczek=zaczek,Dillon_deviation_percent=None if dillon is None else 100*(total/dillon-1),
            Zaczek_deviation_percent=None if zaczek is None else 100*(total/zaczek-1)))
    with (out/'rates_Ar.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    table=['\\begin{tabular}{rrrrr}','\\toprule',
        '$T$/K & C--H (UHF) & O--H & Total (UHF) & Total (ROHF)\\\\','\\midrule']
    for row in rows:
        table.append(f"{row['T_K']:.0f} & "+' & '.join(f'{row[k]*1e12:.4f}' for k in ['UHF_CH','OH','UHF_total','ROHF_total'])+'\\\\')
    table+=['\\bottomrule','\\end{tabular}'];(out/'rates_table.tex').write_text('\n'.join(table)+'\n')
    max_total=max(abs(r['ROHF_total']/r['UHF_total']-1) for r in rows)
    max_channel=max(abs(r['ROHF_CH']/r['UHF_CH']-1) for r in rows)
    q={r:json.loads((source/(r+'_qualification.json')).read_text()) for r in ['UHF','ROHF']}
    pressure=[]
    for ref in ['UHF','ROHF']:
        allrows=json.loads((source/(ref+'_rates.json')).read_text())['rows']
        for T in sorted({r['temperature_K'] for r in allrows}):
            group=[r for r in allrows if r['temperature_K']==T and r['pressure_Pa']>0]
            values=[r['rates_cm3_molecule_s']['H2O+CH2OH']+r['rates_cm3_molecule_s']['H2O+CH3O'] for r in group]
            pressure.append((max(values)-min(values))/min(values))
    summary=dict(rows=rows,branching=branch,
        maximum_ROHF_UHF_total_relative_difference=max_total,maximum_ROHF_UHF_CH_relative_difference=max_channel,
        maximum_pressure_total_relative_span=max(pressure),
        maximum_regraining_relative_difference=max(v['maximum_regraining_relative_difference'] for v in q.values()),
        maximum_flux_closure=max(v['maximum_flux_closure'] for v in q.values()),
        maximum_stationary_residual=max(v['maximum_stationary_residual'] for v in q.values()),
        empirical_shift_kj_mol=0.,new_source_evaluations=0,
        reference_scope='C-H: computed UHF/ROHF composites; O-H: published unadjusted ab-initio origin; all empirical offsets removed')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'pdf.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(1,2,figsize=(7.1,2.9),layout='constrained',gridspec_kw={'width_ratios':[1.3,1]})
    T=np.array([r['T_K'] for r in rows]);ch=np.array([r['UHF_CH'] for r in rows])*1e12;oh=np.array([r['OH'] for r in rows])*1e12
    total=ch+oh;rt=np.array([r['ROHF_total'] for r in rows])*1e12
    ax[0].semilogy(T,total,'o-',color='#263d51',ms=3.5,label='Total, UHF composite')
    ax[0].semilogy(T,rt,'--',color='#808080',lw=1.2,label='Total, ROHF composite')
    ax[0].semilogy(T,ch,'o-',color='#216b87',ms=3,label='C–H abstraction')
    ax[0].semilogy(T,oh,'s-',color='#a94c38',ms=3,label='O–H abstraction')
    qT=np.linspace(210,351,100);ax[0].plot(qT,6.67e-18*qT**2*np.exp(140/qT)*1e12,':',color='#527b47',lw=1.5,label='Dillon correlation')
    ax[0].errorbar([298],[.95],yerr=[.05],fmt='D',ms=4,mfc='white',mec='black',ecolor='black',capsize=2,label='298 K measurement')
    ax[0].set(xlabel='Temperature / K',ylabel='$k$ / ($10^{-12}$ cm$^3$ molecule$^{-1}$ s$^{-1}$)',title='(a) Rates without empirical shifts')
    ax[0].legend(frameon=False,fontsize=6.7,loc='upper left')
    ax[1].plot(T,100*ch/total,'o-',ms=3.5,color='#216b87',label='CH$_2$OH + H$_2$O')
    ax[1].plot(T,100*oh/total,'s-',ms=3.5,color='#a94c38',label='CH$_3$O + H$_2$O')
    ax[1].errorbar([298,393],[11,22],yerr=[3,7],fmt='D',ms=4,mfc='white',mec='#303030',ecolor='#303030',capsize=3,label='Measured CH$_3$O fraction')
    ax[1].set(xlabel='Temperature / K',ylabel='Product fraction / %',ylim=(0,100),title='(b) Product branching')
    ax[1].legend(frameon=False,fontsize=7,loc='center right')
    for a in ax:a.set_xticks([200,300,400,500,600])
    for ext in ['pdf','png','jpg']:fig.savefig(out/('methanol_composite_rates.'+ext),dpi=300)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.root.resolve(),a.output.resolve())
