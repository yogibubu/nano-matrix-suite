"""Propagate archived variational factors and redraw manuscript evidence.

No PES evaluation, field acquisition, trajectory or statistical resampling.
"""
from pathlib import Path
import argparse,csv,hashlib,json,subprocess


def run(root,out):
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise RuntimeError('verified Mac Studio required')
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    report=root/'docs/reports';base=report/'h_nh3_kinetics_20261025/rates.json'
    factor=report/'five_point_nh3_qualification_20261026/Gamma_comparison.csv'
    data=json.loads(base.read_text());factors={float(r['T_K']):r for r in csv.DictReader(factor.open())}
    T=np.array(data['temperatures_K']);raw=np.array(data['raw_rates'][data['names'].index('SCTST+SCT')])
    gamma=np.array([float(factors[t]['Gamma_five_point_dense']) for t in T])
    full=np.array([float(factors[t]['Gamma_complete_field_archived_grid']) for t in T])
    gh=np.array(data['Gamma_harmonic'])
    ref=next(r for r in data['references'] if r['id']=='HNH3_CVTLAT_2011')
    references=dict(zip(ref['temperatures_K'],ref['rates']));rows=[]
    for t,k,g,h,f in zip(T,raw,gamma,gh,full):
        row=dict(T_K=float(t),raw_rate=float(k),harmonic_factor=float(h),five_Hessian_factor=float(g),
            complete_field_factor=float(f),harmonic_rate=float(k*h),five_Hessian_rate=float(k*g),complete_field_rate=float(k*f))
        if t in references:
            row.update(reference_rate=references[t],five_Hessian_deviation_percent=100*(k*g/references[t]-1),
                complete_field_deviation_percent=100*(k*f/references[t]-1))
        rows.append(row)
    evidence=dict(rows=rows,formula='k_variational(T) = Gamma(T) k_SCTST_SCT(T)',
        source_hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [base,factor]},
        new_source_evaluations=0,new_statistical_samples=0)
    (out/'nh3_anharmonic_rates.json').write_text(json.dumps(evidence,indent=2)+'\n')
    with (out/'nh3_anharmonic_rates.csv').open('w',newline='') as stream:
        keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(stream,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows(rows)
    selected=[r for r in rows if r['T_K'] in [300,500,600,1000]]
    table=[r'\begin{tabular}{rrrrrrr}',r'\toprule',r'$T$/K & Scale & +Wagner & Hybrid & $\Gamma_h k$ & $\Gamma_{\rm MT} k$ & Reference\\',r'\midrule']
    wagner=np.array(data['raw_rates'][data['names'].index('Wagner')])
    for r,exponent in zip(selected,[-20,-16,-15,-13]):
        i=int(np.flatnonzero(T==r['T_K'])[0]);scale=10.**exponent
        values=[wagner[i],r['raw_rate'],r['harmonic_rate'],r['five_Hessian_rate'],r['reference_rate']]
        table.append(f"{r['T_K']:.0f} & $10^{{{exponent}}}$ & "+' & '.join(f'{v/scale:.3f}' for v in values)+r'\\')
    table += [r'\bottomrule',r'\end{tabular}'];(out/'nh3_main_table.tex').write_text('\n'.join(table)+'\n')
    table=[r'\begin{tabular}{rrrrr}',r'\toprule',r'$T$/K & Five-Hessian rate & Full-field rate & Five-Hessian/\% & Full-field/\%\\',r'\midrule']
    for r in rows:
        if 'reference_rate' not in r:continue
        def sci(v):
            power=int(np.floor(np.log10(v)));return f'${v/10.**power:.4f}\\times10^{{{power}}}$'
        table.append(f"{r['T_K']:.0f} & {sci(r['five_Hessian_rate'])} & {sci(r['complete_field_rate'])} & {r['five_Hessian_deviation_percent']:+.2f} & {r['complete_field_deviation_percent']:+.2f}"+r'\\')
    table += [r'\bottomrule',r'\end{tabular}'];(out/'nh3_SI_table.tex').write_text('\n'.join(table)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(1,2,figsize=(7.1,3.0),layout='constrained')
    for values,color,style,label in [(raw,'#7b8490','--','SCTST + SCT'),(raw*gh,'#a94c38',':','Harmonic VTST'),
        (raw*gamma,'#216b87','-','Five-Hessian anharmonic VTST'),(raw*full,'#527b47','-.','Complete-field anharmonic VTST')]:
        ax[0].semilogy(1000/T,values,style,color=color,lw=1.4,label=label)
    ax[0].semilogy(1000/np.array(ref['temperatures_K']),ref['rates'],'o',mfc='white',mec='#202020',ms=4,label='Published variational reference')
    ax[0].set(xlabel=r'$1000/T$ / K$^{-1}$',ylabel=r'$k$ / cm$^3$ molecule$^{-1}$ s$^{-1}$',title='(a) Ammonia abstraction rates')
    ax[0].legend(fontsize=6.6,frameon=False)
    for values,color,style,label in [(gh,'#a94c38',':','Harmonic'),(gamma,'#216b87','-','Five Hessians'),(full,'#527b47','-.','Complete fields')]:
        ax[1].plot(T,values,style,color=color,lw=1.5,marker='o',ms=3,label=label)
    ax[1].set(xlabel='Temperature / K',ylabel=r'Variational factor $\Gamma$',ylim=(0,1),title='(b) Anharmonic bottleneck populations')
    ax[1].legend(frameon=False,fontsize=7.5)
    for ext in ['pdf','png']:fig.savefig(out/('nh3_anharmonic_rates.'+ext),dpi=250)
    plt.close(fig)
    source=report/'clary_applications_20261024';read=lambda n:json.loads((source/n).read_text())
    h2=read('h2co_elimination_validation.json');hch=read('pas_hch4_qualification.json');old=read('h_ch4_molecular_rates_internal.json');fields=np.load(source/'pas_hch4_fields.npz')
    fig,axes=plt.subplots(2,2,figsize=(9,6),sharex=True)
    for col,kind in enumerate(['internal','cartesian']):
        ax=axes[0,col];p=h2['path_checks'];s=np.array([r['branch']*r['arc_A_sqrt_amu'] for r in p]);w=np.array([r[kind+'_frequencies_cm'] for r in p])
        s=np.r_[s,0.];w=np.vstack((w,h2['saddle']['signed_frequencies_cm'][1:]));idx=np.argsort(s)
        for j in range(w.shape[1]):ax.plot(s[idx],w[idx,j],marker='o',ms=2.5,lw=1.3,color='#bc4e24' if kind=='cartesian' and j==0 else '#566879')
        ax.set(title=r'H$_2$CO: '+kind,ylabel=r'Transverse frequency / cm$^{-1}$');ax.axhline(0,color='black',lw=.8)
        ax=axes[1,col]
        if kind=='internal':
            s=np.array([r['arc_A_sqrt_amu'] for r in hch['path_points']]);w=np.array([fields[f'internal_{i}_frequencies'][1:] for i in range(len(s))]);idx=np.argsort(s)
        else:
            p=[r for r in old['IRC'] if abs(r['arc_A_sqrt_amu'])<=.511];s=np.array([r['arc_A_sqrt_amu'] for r in p]);w=np.array([r['cartesian_transverse_frequencies_cm'] for r in p]);idx=np.argsort(s)
        for j in range(w.shape[1]):ax.plot(s[idx],w[idx,j],marker='o',ms=2.5,lw=1.3,color='#bc4e24' if kind=='internal' and j<2 else '#566879')
        ax.axhline(0,color='black',lw=.8);ax.fill_between([-.52,.52],-250,0,color='#f8e6df',zorder=-1)
        ax.set(title=r'H + CH$_4$: '+kind,xlabel=r'Signed IRC arc / $\mathrm{\AA}\sqrt{\mathrm{u}}$',ylabel=r'Transverse frequency / cm$^{-1}$',ylim=(-250,max(3400,float(w.max())*1.06)),xlim=(-.52,.52))
    axes[0,0].text(.03,.72,'5 auxiliaries; no transverse primary',transform=axes[0,0].transAxes,va='top',fontsize=8)
    axes[1,0].text(.03,.65,'Orange: primary E doublet',transform=axes[1,0].transAxes,va='top',fontsize=8)
    fig.tight_layout()
    for ext in ['pdf','png']:fig.savefig(out/('transverse_frequency_profiles.'+ext),dpi=220)
    print(json.dumps(selected,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.root.resolve(),a.output.resolve())
