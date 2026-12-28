"""Compare qualified-domain emission with the existing absorption calibration."""
from pathlib import Path
import argparse,json,socket
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('organic',type=Path);p.add_argument('emission',type=Path);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    prior=json.loads((a.organic/'comparison.json').read_text())['cases']['p-terphenyl-emission'];shift=prior['shared_absorption_alignment_cm'];exp=json.loads((a.organic/'p-terphenyl-emission-experiment.json').read_text());x=np.array(exp['wavelength_nm'],float);y=np.array(exp['value'],float);keep=(x>=300)&(x<=410);x=x[keep];y=y[keep];y/=y.max();profiles={};results={}
    def profile(path):
        d=np.loadtxt(path,skiprows=1);v=np.interp(1e7/x-shift,d[:,0],d[:,1],left=0,right=0)*(1e7/x)**5/1e7;return v/v.max()
    old=profile(a.organic/'calculations/p-terphenyl-emission/fine-spectrum.tsv')
    for path in sorted(a.emission.glob('emission-basis*.tsv')):
        count=int(path.stem.split('basis')[1]);v=profile(path);profiles[count]=v;results[str(count)]=dict(maximum_nm=float(x[np.argmax(v)]),peak_normalized_RMS=float(np.sqrt(np.mean((v-y)**2))),absorption_shift_cm=shift)
    if not results:raise ValueError('No completed emission profiles')
    fig,axes=plt.subplots(1,2,figsize=(9,3.3),layout='constrained');ax=axes[0];ax.plot(x,y,color='black',label='Experiment');ax.plot(x,old,'--',color='#888888',label='Harmonic');ax.plot(x,profiles[max(profiles)],color='#167c80',label='Two torsions + harmonic bath');ax.set(xlabel='Wavelength / nm',ylabel='Peak-normalized emission',xlim=(300,410));ax.legend(frameon=False,fontsize=8)
    ax=axes[1]
    for count,v in profiles.items():ax.plot(x,v-profiles[max(profiles)],label=f'{count} functions / rotor')
    ax.set(xlabel='Wavelength / nm',ylabel='Difference from largest basis',xlim=(300,410));ax.legend(frameon=False,fontsize=8)
    fig.savefig(a.emission/'torsional_emission_comparison.pdf');fig.savefig(a.emission/'torsional_emission_comparison.png',dpi=160);plt.close(fig)
    report=dict(shared_absorption_shift_cm=shift,emission_shift_fitted=False,temperature_K=298.15,Gaussian_sigma_cm=100.,experimental_maximum_nm=float(x[np.argmax(y)]),harmonic_RMS=float(np.sqrt(np.mean((old-y)**2))),cases=results)
    (a.emission/'experiment-comparison.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
