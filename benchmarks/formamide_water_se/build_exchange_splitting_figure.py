"""Compare saved water-exchange LOCK diagnostics with measured doublets."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('electronic','published','experimental','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--electronic-label',default='revDSD prescribed path')
    a=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Use a verified remote host')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
    electronic=json.loads((a.electronic/'result.json').read_text())
    published=json.loads((a.published/'result.json').read_text())
    experiment=json.loads(a.experimental.read_text())['Ic']['doublets']
    curves=[]
    for data in (electronic,published):
        fit=json.loads((Path(data['source'])/'torsion_potential_fit.json').read_text())
        c=np.array(fit['coefficients_cm1']);n=(len(c)-1)//2
        dense=np.linspace(-np.pi,np.pi,16385)
        values=lambda q:c[0]+sum(c[k]*np.cos(2*k*q)+c[n+k]*np.sin(2*k*q) for k in range(1,n+1))
        origin=dense[np.argmin(values(dense))];q=np.linspace(-np.pi/2,np.pi/2,601)
        curves.append((np.degrees(q),values(q+origin)-values(origin)))
    fig,axes=plt.subplots(1,2,figsize=(10.2,3.8),layout='constrained')
    colors=['#b1483f','#256f91'];names=[a.electronic_label,'Published fitted model']
    for data,(q,V),color,name in zip((electronic,published),curves,colors,names):
        axes[0].plot(q,V,color=color,lw=2,label=name)
        rows=[r for r in data['transitions'] if r['J_upper']>=2]
        axes[1].plot([r['J_upper'] for r in rows],[abs(r['even_minus_odd_MHz']) for r in rows],
                     'o-',color=color,lw=1.8,label=name)
    J=range(2,6);targets=[]
    for j in J:
        v=[abs(x['delta_frequency_MHz']) for x in experiment if x['quantum_numbers'][0]==j]
        targets.append(dict(J=j,mean_MHz=float(np.mean(v)),minimum_MHz=min(v),maximum_MHz=max(v)))
    mean=np.array([x['mean_MHz'] for x in targets])
    axes[1].errorbar(list(J),mean,yerr=[mean-np.array([x['minimum_MHz'] for x in targets]),
        np.array([x['maximum_MHz'] for x in targets])-mean],fmt='s',color='#20252b',capsize=3,label='MW doublets (SI Table 15)')
    axes[0].set(xlabel='Angle from a potential minimum / degree',ylabel='Potential / cm$^{-1}$',xlim=(-90,90))
    axes[1].set(xlabel='Upper rotational quantum number $J$',ylabel='Rotational doublet separation / MHz',xticks=list(J))
    for ax in axes:
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=8)
    axes[0].set_title('(a) Different prescribed potentials',loc='left',fontsize=11)
    axes[1].set_title(r'(b) $J_{0,J}\leftarrow(J-1)_{0,J-1}$',loc='left',fontsize=11)
    a.output.mkdir(parents=True,exist_ok=True)
    for suffix in ('pdf','png'):fig.savefig(a.output/('Ic_exchange_diagnostic.'+suffix),dpi=220)
    report=dict(new_QM=0,diagnostic_only=True,independent_prediction=False,
        caution='Published model is fitted to MW and shown as an operator control; the electronic result retains its declared path and nuclear-motion approximations. Hyperfine terms are absent in LOCK diagnostics.',
        experimental_ranges=targets,
        sources={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in
                 [a.electronic/'result.json',a.published/'result.json',a.experimental]})
    (a.output/'figure_provenance.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
