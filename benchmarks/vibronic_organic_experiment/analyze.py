"""Compare new standalone SATI spectra with primary PhotochemCAD arrays."""
from pathlib import Path
import argparse,json,socket
import numpy as np
from scipy.signal import find_peaks
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();r=a.root
    assert socket.getfqdn()=='oracle.sns.it'
    calculations=json.loads((r/'calculations/summary.json').read_text())
    updated=r/'fcht-calculations/summary.json'
    if updated.exists():calculations['cases'].update(json.loads(updated.read_text())['cases'])
    windows={'anthracene':{'absorption':(300.,400.),'emission':(365.,520.)},'p-terphenyl':{'absorption':(240.,320.),'emission':(300.,410.)}}
    fig,axes=plt.subplots(2,2,figsize=(10,6.6),layout='constrained')
    report={'host':socket.getfqdn(),'temperature_K':300.,'Gaussian_sigma_cm':100.,'normalization':'Unit peak separately in each declared wavelength window; no frequency scaling','alignment':'One rigid wavenumber shift per molecule, anthracene: lowest-energy resolved absorption band to calculated origin; p-terphenyl: absorption-envelope maxima; shift transferred unchanged to emission','cases':{}}
    profiles={}
    for row,name in enumerate(['anthracene','p-terphenyl']):
        shift=None;peaks={}
        for col,kind in enumerate(['absorption','emission']):
            case=name+'-'+kind
            exp=json.loads((r/(case+'-experiment.json')).read_text());x=np.asarray(exp['wavelength_nm'],float);y=np.asarray(exp['value'],float)
            lo,hi=windows[name][kind];keep=(x>=lo)&(x<=hi);x=x[keep];y=y[keep]
            directory='fcht-calculations' if updated.exists() and name=='anthracene' else 'calculations'
            model=np.loadtxt(r/directory/case/'fine-spectrum.tsv',skiprows=1);nu=model[:,0];density=model[:,1]
            # Absorption is a pointwise cross section. Photon emission is a
            # density: include the cubic frequency factor and cm^-1 -> nm Jacobian.
            factor=nu if kind=='absorption' else nu**3*nu**2/1e7
            signal=density*factor
            raw=np.interp(1e7/x,nu,signal,left=0.,right=0.)
            exp_peak=float(x[np.argmax(y)]);calc_peak=float(1e7/nu[np.argmax(signal)])
            if kind=='absorption':
                anchors,_=find_peaks(y/max(y),prominence=.08,distance=max(1,int(5/np.median(np.diff(x)))))
                if not len(anchors):raise ValueError('Resolved absorption anchor required')
                anchor_nm=float(x[anchors[-1]]) if name=='anthracene' else exp_peak
                reference=calculations['cases'][case]['origin_cm'] if name=='anthracene' else 1e7/calc_peak
                shift=1e7/anchor_nm-reference
            # Shift the nuclear strength distribution before the photon prefactor.
            aligned=np.interp(1e7/x-shift,nu,density,left=0.,right=0.)
            aligned*=1e7/x if kind=='absorption' else (1e7/x)**5/1e7
            yn=y/max(y);raw_norm=raw/max(raw);aligned_norm=aligned/max(aligned)
            exp_indices,_=find_peaks(yn,prominence=.08,distance=max(1,int(5/np.median(np.diff(x)))))
            calc_indices,_=find_peaks(aligned_norm,prominence=.08,distance=max(1,int(5/np.median(np.diff(x)))))
            item=dict(window_nm=[lo,hi],experimental_maximum_nm=exp_peak,calculated_raw_maximum_nm=calc_peak,calculated_shifted_maximum_nm=float(x[np.argmax(aligned)]),shared_absorption_alignment_cm=float(shift),absorption_anchor_nm=anchor_nm,raw_peak_normalized_RMSE=float(np.sqrt(np.mean((raw_norm-yn)**2))),shifted_peak_normalized_RMSE=float(np.sqrt(np.mean((aligned_norm-yn)**2))),experimental_peak_positions_nm=x[exp_indices].tolist(),calculated_shifted_peak_positions_nm=x[calc_indices].tolist(),operator=calculations['cases'][case]['operator'])
            if updated.exists() and name=='anthracene':
                previous=np.loadtxt(r/'calculations'/case/'fine-spectrum.tsv',skiprows=1)
                fc=np.interp(1e7/x-shift,previous[:,0],previous[:,1],left=0.,right=0.)
                fc*=1e7/x if kind=='absorption' else (1e7/x)**5/1e7
                fc/=max(fc)
                item['FC_only_shifted_RMSE']=float(np.sqrt(np.mean((fc-yn)**2)))
                profiles['FC_only_'+kind]=np.column_stack([x,yn,fc,aligned_norm])
            report['cases'][case]=item;peaks[kind]=item
            profiles[case.replace('-','_')]=np.column_stack([x,y,raw,aligned])
            ax=axes[row,col];ax.plot(x,yn,color='black',lw=1.4,label='Experiment');ax.plot(x,raw_norm,color='#246eaa',lw=1.3,label='Calculated, raw');ax.plot(x,aligned_norm,'--',color='#ca7a20',lw=1.2,label='Calculated, shared shift');ax.set(xlim=(lo,hi),ylim=(-.02,1.1),xlabel='Wavelength / nm',ylabel='Peak-normalized signal',title=f'{name.capitalize()} · {kind} ({item["operator"]})');ax.legend(frameon=False,fontsize=8)
        report[name+'_Stokes_cm']=dict(experimental=1e7/peaks['absorption']['experimental_maximum_nm']-1e7/peaks['emission']['experimental_maximum_nm'],calculated=1e7/peaks['absorption']['calculated_raw_maximum_nm']-1e7/peaks['emission']['calculated_raw_maximum_nm'])
    fig.savefig(r/'organic_experimental_comparison.pdf');fig.savefig(r/'organic_experimental_comparison.png',dpi=180);plt.close(fig)
    if updated.exists():
        comparison,axs=plt.subplots(1,2,figsize=(9,3.2),layout='constrained')
        for ax,kind in zip(axs,['absorption','emission']):
            d=profiles['FC_only_'+kind]
            ax.plot(d[:,0],d[:,1],color='black',label='Experiment')
            ax.plot(d[:,0],d[:,2],'--',color='#777777',label='FC')
            ax.plot(d[:,0],d[:,3],color='#246eaa',label='FC+HT')
            ax.set(xlabel='Wavelength / nm',ylabel='Peak-normalized signal',title='Anthracene · '+kind);ax.legend(frameon=False)
        comparison.savefig(r/'anthracene_FC_FCHT_experiment.pdf');plt.close(comparison)
    np.savez_compressed(r/'profiles.npz',**profiles)
    (r/'comparison.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
