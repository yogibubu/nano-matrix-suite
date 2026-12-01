"""Produce tracked, compact qualification and molecular spectral figure."""
from pathlib import Path
import json
import numpy as np
from scipy import fft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PHASE=2*np.pi*2.99792458e-5
FOLDER=Path(__file__).parent


def audit_td(stem):
    path=FOLDER/(stem+'.json');meta=json.loads(path.read_text());a=np.load(path.with_suffix('.npz'))
    t=a['times_fs'][::2];origin=meta['origin_cm'];spacing=PHASE*.25;length=2*(len(t)-1)
    batch=np.array([a['correlation_'+k][::2]*np.exp(1j*origin*PHASE*t)*np.exp(-.5*(100.*PHASE*t)**2) for k in ('FC','HT','interference')])
    y=fft.fftshift(fft.hfft(batch.conj(),n=length,axis=-1),axes=-1).sum(axis=0)*spacing/(2*np.pi)
    x=fft.fftshift(2*np.pi*fft.fftfreq(length,d=spacing))+origin
    xx=a['wavenumbers_cm'];yy=a['density_au2_per_cm'];keep=(xx>=x[0])&(xx<=x[-1])
    delta=np.interp(xx[keep],x,y)-yy[keep];strength=meta['diagnostics']['zero_time_sum_rule']['total']
    meta['diagnostics'].update(compared_time_steps_fs=[.25,.125],fixed_window_fs=512.,
        time_step_L1_over_strength=float(np.sum(abs(delta))*(xx[1]-xx[0])/strength),
        time_step_relative_peak_error=float(np.max(abs(delta))/np.max(abs(yy))))
    path.write_text(json.dumps(meta,indent=2)+'\n');return meta


def main():
    summary={};previous=FOLDER/'qualification.json'
    if previous.exists():
        summary={k:v for k,v in json.loads(previous.read_text()).items() if k not in {'anthracene','p-terphenyl'}}
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.0),layout='constrained')
    for ax,(name,pes,title) in zip(axes,[('anthracene','AH','Anthracene: local minima / FC'),('p-terphenyl','VH','p-Terphenyl: gVH / FC+HT')],strict=True):
        stem=f'{name}_ESALC_{pes}';ti=json.loads((FOLDER/f'{stem}_TI_production.json').read_text())
        spectra={}
        for temp in (0,300):
            td=audit_td(f'{stem}_TD_{temp}K');a=np.load(FOLDER/f'{stem}_TD_{temp}K.npz');spectra[temp]=(a,td)
        t=np.load(FOLDER/f'{stem}_TI_production_profile.npz');z=spectra[0][0]
        cdf=np.cumsum(np.maximum(z['density_au2_per_cm'],0));cdf/=cdf[-1]
        lo=np.interp(.0005,cdf,z['wavenumbers_cm'])-300.;hi=np.interp(.9995,cdf,z['wavenumbers_cm'])+300.
        warm=spectra[300][0];warm_cdf=np.cumsum(np.maximum(warm['density_au2_per_cm'],0));warm_cdf/=warm_cdf[-1]
        lo=min(lo,np.interp(.0005,warm_cdf,warm['wavenumbers_cm'])-300.);hi=max(hi,np.interp(.9995,warm_cdf,warm['wavenumbers_cm'])+300.)
        ax.plot(z['wavenumbers_cm'],1000*z['density_au2_per_cm'],color='#20252b',lw=1.7,label='TD, 0 K')
        ax.plot(t['wavenumbers_cm'],1000*t['density_au2_per_cm'],color='#2676af',lw=1.15,ls='--',label='TI, 0 K')
        a=spectra[300][0];ax.plot(a['wavenumbers_cm'],1000*a['density_au2_per_cm'],color='#b95334',lw=1.25,label='TD, 300 K')
        ax.set_xlim(lo,hi);ax.set_ylim(bottom=0);ax.set_title(title,fontsize=9);ax.set_xlabel(r'Wavenumber / cm$^{-1}$')
        ax.tick_params(labelsize=7.5);ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,fontsize=7.5)
        ax.set_ylabel(r'Dipole-strength density / $10^{-3}$ a.u.$^2$ cm',fontsize=9)
        ax.text(.98,.88,f"TI: {100*ti['diagnostics']['captured_fraction']:.0f}% retained",transform=ax.transAxes,ha='right',fontsize=8)
        summary[name]=dict(potential=pes,modes=len(np.load(FOLDER/f'{stem}_model.npz')['wi']),
            TI=ti['diagnostics'],wall_seconds_compute=ti.get('wall_seconds_compute'),
            independent_TI_TD_nonzero_time_difference=ti['TI_TD_maximum_nonzero_time_difference'],
            TD_0K=spectra[0][1]['diagnostics'],TD_300K=spectra[300][1]['diagnostics'])
    fig.savefig(FOLDER/'molecular_spectra.pdf');fig.savefig(FOLDER/'molecular_spectra.png',dpi=180);plt.close(fig)
    (FOLDER/'qualification.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:dict(capture=v['TI']['captured_fraction'],classes=v['TI']['maximum_class_evaluated'],
        alias_300K=v['TD_300K']['time_step_L1_over_strength'],nonzero_TI_TD=v['independent_TI_TD_nonzero_time_difference']) for k,v in summary.items() if isinstance(v,dict) and 'TI' in v},indent=2))


if __name__=='__main__':main()
