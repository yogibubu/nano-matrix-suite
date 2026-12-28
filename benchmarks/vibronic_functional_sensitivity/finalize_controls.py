"""Archive matched spectral observables and publication plots from completed jobs."""
import argparse
import json
from pathlib import Path
import socket
import numpy as np
from scipy.integrate import trapezoid
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def profile_difference(first,second):
    a=np.loadtxt(first,skiprows=1);b=np.loadtxt(second,skiprows=1)
    if not np.allclose(a[:,0],b[:,0],atol=1e-8,rtol=0):raise ValueError('Matched profile axes required')
    x=a[:,0];y=a[:,1]/trapezoid(a[:,1],x);z=b[:,1]/trapezoid(b[:,1],x)
    return dict(L1=float(trapezoid(abs(y-z),x)),peak_normalized_difference=float(max(abs(y-z))/max(z)),
        centroid_change_cm=float(trapezoid(x*(y-z),x)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','organic','output'):p.add_argument(name,type=Path)
    p.add_argument('--expected-host',required=True);a=p.parse_args()
    if socket.getfqdn()!=a.expected_host:raise RuntimeError('Compute host identity mismatch')
    r=a.root;a.output.mkdir(parents=True,exist_ok=True)
    report=dict(host=socket.getfqdn(),new_electronic_jobs=0,one_rotor_basis_controls={})
    for rotor in (0,1):
        directory=r/f'one-rotor{rotor}-20261102'
        report['one_rotor_basis_controls'][str(rotor)]={f'{left}_vs_{right}':profile_difference(
            directory/f'emission-basis{left}.tsv',directory/f'emission-basis{right}.tsv') for left,right in ((61,81),(81,101))}
    raw=json.loads((a.organic/'p-terphenyl-emission-experiment.json').read_text())
    shift=json.loads((a.organic/'comparison.json').read_text())['cases']['p-terphenyl-emission']['shared_absorption_alignment_cm']
    x=np.asarray(raw['wavelength_nm'],float);y=np.asarray(raw['value'],float);live=(x>=300)&(x<=410);x=x[live];y=y[live]/y[live].max()
    models={'Harmonic':r/'torsion-fullHT-44/harmonic-298.tsv',
        'One DVR rotor A + 89 harmonic':r/'one-rotor0-20261102/emission-basis101.tsv',
        'One DVR rotor B + 89 harmonic':r/'one-rotor1-20261102/emission-basis101.tsv',
        'Two DVR rotors + 88 harmonic':r/'torsion-fullHT-44/emission-fullHT-basis71.tsv',
        'Two DVR rotors + responding bath':r/'torsion-displaced-overlaps-44/order17-pop1e-07-bin1-basis61.tsv'}
    fig,ax=plt.subplots(figsize=(6.8,3.7),layout='constrained');ax.plot(x,y,'k',label='Experiment',lw=1.5);columns=[x,y]
    metrics={}
    for name,path in models.items():
        d=np.loadtxt(path,skiprows=1);v=np.interp(1e7/x-shift,d[:,0],d[:,1],left=0,right=0)*(1e7/x)**5/1e7;v/=max(v)
        ax.plot(x,v,label=name,lw=1.2,ls='--' if 'rotor B' in name else '-');columns.append(v)
        shoulder=(x>=318)&(x<=328);main=(x>=332)&(x<=345)
        metrics[name]=dict(maximum_nm=float(x[np.argmax(v)]),peak_normalized_RMS=float(np.sqrt(np.mean((v-y)**2))),
            shoulder_main_area_ratio=float(trapezoid(v[shoulder],x[shoulder])/trapezoid(v[main],x[main])))
    ax.set(xlim=(305,395),xlabel='Wavelength / nm',ylabel='Peak-normalized emission');ax.legend(frameon=False,fontsize=7)
    fig.savefig(a.output/'one_two_rotor_ablation.pdf');fig.savefig(a.output/'one_two_rotor_ablation.png',dpi=170);plt.close(fig)
    np.savetxt(a.output/'one_two_rotor_ablation.tsv',np.array(columns).T,header='wavelength_nm experiment harmonic one_DVR_A one_DVR_B two_DVR two_DVR_bath_response')
    report['one_two_rotor_observables']=metrics;report['shared_absorption_shift_cm']=shift
    esd=json.loads((r/'esd-fcht-full-comparison-20261102/result.json').read_text());report['ESD_FCHT']=esd
    data=np.loadtxt(r/'esd-fcht-full-comparison-20261102/comparison.tsv',skiprows=1)
    fig,axes=plt.subplots(2,1,figsize=(6.8,4.8),sharex=True,layout='constrained',gridspec_kw={'height_ratios':[2,1]})
    for name,column,color in [('Total',8,'#244c8c'),('FC',2,'#a36a2d'),('HT + interference',5,'#517b45')]:
        axes[0].plot(data[:,0],data[:,column],label='Native '+name,color=color)
    axes[0].plot(data[:,0],data[:,7],color='k',lw=.7,ls=':',label='ESD total (unmodified)')
    peak=data[:,8].max();axes[1].plot(data[:,0],100*(data[:,7]-data[:,8])/peak,label='Original ESD - native')
    axes[1].plot(data[:,0],100*(data[:,9]-data[:,8])/peak,label='Endpoint audit - native')
    axes[0].set(ylabel='Molar absorptivity');axes[1].set(xlim=(26000,38000),xlabel='Wavenumber / cm$^{-1}$',ylabel='Residual / % of peak')
    for ax in axes:ax.legend(frameon=False,fontsize=7)
    fig.savefig(a.output/'ESD_FCHT_comparison.pdf');fig.savefig(a.output/'ESD_FCHT_comparison.png',dpi=170);plt.close(fig)
    cam=json.loads((r/'camphor-functional-comparison-final-20261102/result.json').read_text());report['camphor_functional']=cam
    fig,ax=plt.subplots(figsize=(6.8,3.6),layout='constrained')
    for index,label in enumerate(cam['cases']):
        z=np.load(r/'camphor-functional-comparison-final-20261102'/(label+'.npz'))
        if index==0:ax.plot(z['wavelength_nm'],z['experimental_g'],'k',label='Experiment')
        ax.plot(z['wavelength_nm'],z['calculated_g'],label=label)
    ax.set(xlabel='Wavelength / nm',ylabel='Dissymmetry, matched enantiomer');ax.legend(frameon=False,fontsize=8)
    fig.savefig(a.output/'camphor_functional_sensitivity.pdf');fig.savefig(a.output/'camphor_functional_sensitivity.png',dpi=170);plt.close(fig)
    delta=json.loads((r/'torsion-functional-delta-20261102/result.json').read_text());report['torsion_functional']=delta
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k in ('one_rotor_basis_controls','one_two_rotor_observables')},indent=2))


if __name__=='__main__':main()
