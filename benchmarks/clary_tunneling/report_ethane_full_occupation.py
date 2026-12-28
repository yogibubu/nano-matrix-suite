"""Figures and compact manuscript tables for the complete ethane trace."""
from pathlib import Path
import json,subprocess
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'docs/reports/ethane_full_occupation_20261102'


def sci(x):
    exponent=int(np.floor(np.log10(x)));return rf'${x/10.**exponent:.3f}\times10^{{{exponent}}}$'


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise RuntimeError('Verified Mac Studio required')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r=json.loads((OUT/'rates.json').read_text());t=np.array(r['temperatures_K']);rates=np.array(r['rates'])
    ref_path=ROOT/'docs/reports/clary_applications_20261024/extended_polyatomic_campaign_20261025/H_C2H6/published_reference_rates.json'
    if not ref_path.exists():ref_path=ROOT/'ethane_kinetic_source/published_reference_rates.json'
    ref=json.loads(ref_path.read_text())
    lookup=dict(zip(ref['temperatures_K'],ref['RPMD']));mask=np.array([x in lookup for x in t]);values=np.array([lookup[x]for x in t[mask]])
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(1,2,figsize=(9.2,3.5),layout='constrained')
    for curve,label,color in zip(rates,['SCT','SCTST + SCT'],['#76808c','#176b90']):
        ax[0].semilogy(t,curve,'-',color=color,label=label,lw=1.8)
        ax[1].plot(t[mask],curve[mask]/values,'o-',color=color,label=label,ms=3.5,lw=1.5)
    ax[0].semilogy(t[mask],values,'o',color='black',label='Same-PES path-integral reference',ms=4)
    expmask=t>=298;ax[0].semilogy(t[expmask],1.63e-10*np.exp(-4640/t[expmask]),'--',color='#a45070',label='Evaluated experimental law',lw=1.2)
    ax[0].set(xlabel='Temperature / K',ylabel=r'$k$ / cm$^3$ molecule$^{-1}$ s$^{-1}$');ax[0].legend(fontsize=7,frameon=False)
    ax[1].axhline(1,color='black',lw=.8);ax[1].set(xlabel='Temperature / K',ylabel='Rate / same-PES reference');ax[1].legend(frameon=False,fontsize=8)
    fig.savefig(OUT/'complete_ethane_accuracy.pdf');fig.savefig(OUT/'complete_ethane_accuracy.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(9.2,3.2),layout='constrained')
    ax[0].plot(t,100*np.array(r['coupled_vs_native_gap_rate_change']),'o-',color='#176b90',lw=1.8,ms=4);ax[0].axhline(0,color='black',lw=.7)
    ax[0].set(xlabel='Temperature / K',ylabel='Coupled / fixed-gap change / %')
    ax[1].plot(t,100*np.array(r['tail_rate_fraction'])[1],'o-',color='#176b90',lw=1.8,ms=4)
    ax[1].set(xlabel='Temperature / K',ylabel='Rate from more than two quanta / %',ylim=(0,100))
    fig.savefig(OUT/'complete_ethane_tail.pdf');fig.savefig(OUT/'complete_ethane_tail.png',dpi=180);plt.close(fig)
    lines=[r'\begin{table}[htbp]',r'\centering',r'\caption{Complete coupled ethane statistics. Rates are in cm$^3$ molecule$^{-1}$ s$^{-1}$; changes use the same native-gap control.}',r'\label{tab:ethanefulltail}',r'\begin{tabular}{rrrrr}\toprule',r'$T$/K & SCT & SCTST+SCT & Change/\% & High sector/\%\\\midrule']
    for i,temp in enumerate(t):lines.append(f'{temp:.0f} & {sci(rates[0,i])} & {sci(rates[1,i])} & {100*r["coupled_vs_native_gap_rate_change"][i]:+.3f} & {100*r["tail_rate_fraction"][1][i]:.2f}'+r'\\')
    lines += [r'\bottomrule\end{tabular}',r'\end{table}']
    lines += [r'The high sector comprises occupations with more than two total quanta.',
        r'The largest paired energy-quadrature change is 0.0018\%. The largest',
        r'TS-numerator Wang--Landau standard error is 0.145\%; including the',
        r'independent reactant partition gives 0.166\%. The omitted torsional',
        rf'unit-transmission bound is at most {100*max(r["omitted_LAM_relative_upper_bound"]):.3f}\% of the rate. Channels using',
        r'SCT instead of an inadmissible local core contribute at most 0.0018\%.',
        r'The complete reactant partition changes by at most 0.98\% relative to',
        r'the matched native-gap control. No reference rate is used to adjust the model.']
    (OUT/'manuscript_numbers.tex').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
