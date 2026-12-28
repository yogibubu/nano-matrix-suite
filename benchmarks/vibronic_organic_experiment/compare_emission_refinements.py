"""Matched-temperature emission observables with a fixed absorption calibration."""
from pathlib import Path
import argparse,json,socket
import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import find_peaks
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('organic',type=Path);p.add_argument('--extra-profile',action='append',default=[],metavar='LABEL=PATH');p.add_argument('--output',type=Path);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    directory=a.root/'torsion-fullHT-44';shift=json.loads((a.organic/'comparison.json').read_text())['cases']['p-terphenyl-emission']['shared_absorption_alignment_cm'];raw=json.loads((a.organic/'p-terphenyl-emission-experiment.json').read_text());x=np.asarray(raw['wavelength_nm'],float);y=np.asarray(raw['value'],float);live=(x>=300)&(x<=410);x=x[live];y=y[live]/y[live].max();models={'harmonic':directory/'harmonic-298.tsv','rotor_FC':directory/'emission-rotorFC-basis71.tsv','full_HT':directory/'emission-fullHT-basis71.tsv'}
    for modes in (3,6,88,'fraction950','fraction990'):
        found=sorted((a.root/'torsion-bath-response-44').glob(f'emission-response{modes}-basis*.tsv'),key=lambda p:int(p.stem.split('basis')[-1]));path=found[-1] if found else a.root/'missing-profile'
        if path.exists():models[f'response_{modes}']=path
    displaced=sorted((a.root/'torsion-displaced-overlaps-44').glob('order*-pop1e-07-bin1.tsv'),key=lambda p:int(p.stem.split('-')[0][5:]))
    for path in displaced:models['displaced_'+path.stem.split('-')[0]]=path
    final_displaced=a.root/'torsion-displaced-overlaps-44/order17-pop1e-07-bin1-basis61.tsv'
    if final_displaced.exists():models['displaced_final']=final_displaced
    displaced_key='displaced_final' if final_displaced.exists() else ('displaced_'+displaced[-1].stem.split('-')[0] if displaced else None)
    for specification in a.extra_profile:
        label,path=specification.split('=',1)
        if not label or label in models:raise ValueError('Unique extra profile labels required')
        models[label]=Path(path)
    output=a.output or directory;output.mkdir(parents=True,exist_ok=True)
    def band_ratio(v):
        shoulder=(x>=318)&(x<=328);main=(x>=332)&(x<=345);return float(trapezoid(v[shoulder],x[shoulder])/trapezoid(v[main],x[main]))
    profiles={};report=dict(host=socket.getfqdn(),temperature_K=298.15,Gaussian_sigma_cm=100.,shared_absorption_shift_cm=shift,emission_shift_fitted=False,experimental_maximum_nm=float(x[np.argmax(y)]),experimental_shoulder_main_area_ratio=band_ratio(y),cases={})
    for name,path in models.items():
        d=np.loadtxt(path,skiprows=1);v=np.interp(1e7/x-shift,d[:,0],d[:,1],left=0,right=0)*(1e7/x)**5/1e7;v/=v.max();profiles[name]=v;peaks,_=find_peaks(v,prominence=.025);variants=[]
        for low,high in ((300,410),(305,410),(300,405)):
            keep=(x>=low)&(x<=high)
            for delta in (-100.,0.,100.):
                trial=np.interp(1e7/x-shift-delta,d[:,0],d[:,1],left=0,right=0)*(1e7/x)**5/1e7
                for norm in ('peak','area'):
                    e=y[keep];c=trial[keep];e=e/(e.max() if norm=='peak' else trapezoid(e,x[keep]));c=c/(c.max() if norm=='peak' else trapezoid(c,x[keep]));variants.append(float(np.sqrt(np.mean((c-e)**2))/max(e)))
        report['cases'][name]=dict(maximum_nm=float(x[np.argmax(v)]),peak_normalized_RMS=float(np.sqrt(np.mean((v-y)**2))),shoulder_main_area_ratio=band_ratio(v),resolved_peaks_nm=x[peaks].tolist(),protocol_variant_RMS=variants)
    reference=np.loadtxt(models['full_HT'],skiprows=1);axis=reference[:,0];reference[:,1]/trapezoid(reference[:,1],axis);controls={}
    for name,path in [('HT_basis61',directory/'emission-fullHT-basis61.tsv')]+[(f'response{m}_basis41',a.root/f'torsion-bath-response-44/emission-response{m}-basis41.tsv') for m in (3,6,88)]:
        if not path.exists():continue
        d=np.loadtxt(path,skiprows=1);refpath=directory/'emission-fullHT-basis71.tsv' if name.startswith('HT') else a.root/f"torsion-bath-response-44/emission-response{name.split('_')[0].replace('response','')}-basis51.tsv";r=np.loadtxt(refpath,skiprows=1);v=d[:,1]/trapezoid(d[:,1],d[:,0]);b=r[:,1]/trapezoid(r[:,1],r[:,0]);controls[name]=dict(L1=float(trapezoid(abs(v-b),d[:,0])),peak_normalized_difference=float(abs(v-b).max()/b.max()),centroid_change_cm=float(trapezoid(d[:,0]*(v-b),d[:,0])))
    report['basis_controls']=controls
    def profile_control(path):
        d=np.loadtxt(path,skiprows=1);r=np.loadtxt(a.root/'torsion-bath-response-44/emission-response88-basis61.tsv',skiprows=1);axis=r[:,0];v=d[:,1]/trapezoid(d[:,1],axis);b=r[:,1]/trapezoid(r[:,1],axis);row=dict(L1=float(trapezoid(abs(v-b),axis)),peak_normalized_difference=float(abs(v-b).max()/b.max()),centroid_change_cm=float(trapezoid(axis*(v-b),axis)));row['passed']=row['L1']<=.01 and row['peak_normalized_difference']<=.01 and abs(row['centroid_change_cm'])<=5.;return row
    report['response_controls']={label:profile_control(a.root/'torsion-bath-response-44'/name) for label,name in [('basis51_vs61','emission-response88-basis51.tsv'),('selection95','emission-responsefraction950-basis51.tsv'),('selection99','emission-responsefraction990-basis51.tsv')]}
    report['displaced_overlap_controls']={}
    for previous,current in zip(displaced,displaced[1:]):
        d=np.loadtxt(previous,skiprows=1);r=np.loadtxt(current,skiprows=1);axis=r[:,0];v=d[:,1]/trapezoid(d[:,1],axis);b=r[:,1]/trapezoid(r[:,1],axis)
        row=dict(L1=float(trapezoid(abs(v-b),axis)),peak_normalized_difference=float(abs(v-b).max()/b.max()),centroid_change_cm=float(trapezoid(axis*(v-b),axis)))
        row['passed']=row['L1']<=.01 and row['peak_normalized_difference']<=.01 and abs(row['centroid_change_cm'])<=5.
        report['displaced_overlap_controls'][previous.stem.split('-')[0]+'_vs_'+current.stem.split('-')[0]]=row
    audit=json.loads((a.root/'torsion-bath-response-44/minimum-audit.json').read_text());report['additional_minima']={s:v['additional_interior_minima'] for s,v in audit['states'].items()}
    fig,axes=plt.subplots(1,2,figsize=(9,3.3),layout='constrained');ax=axes[0];ax.plot(x,y,color='black',label='Experiment');colors={'harmonic':'#888888','rotor_FC':'#2d8a93','full_HT':'#b45b30','response_88':'#70549b'}
    for name in ('harmonic','rotor_FC','full_HT','response_88'):
        if name in profiles:ax.plot(x,profiles[name],label={'harmonic':'Harmonic','rotor_FC':'DVR, rotor FC','full_HT':'DVR, full FC+HT','response_88':'DVR + adiabatic bath response'}[name],color=colors[name],lw=1.2)
    if displaced_key:ax.plot(x,profiles[displaced_key],label='DVR + displaced bath overlaps',color='#346c3c',lw=1.3)
    ax.set(xlabel='Wavelength / nm',ylabel='Peak-normalized emission',xlim=(300,410));ax.legend(frameon=False,fontsize=7)
    ax=axes[1];ax.plot(x,y,color='black',label='Experiment')
    for name in ('full_HT','response_3','response_6','response_fraction990','response_88'):
        if name in profiles:ax.plot(x,profiles[name],label={'full_HT':'No bath response','response_3':'3 forces / surface','response_6':'6 forces / surface','response_88':'All 88 forces / surface','response_fraction950':'95% response (9 / 15 forces)','response_fraction990':'99% response (16 / 24 forces)'}[name],lw=1.2)
    if displaced_key:ax.plot(x,profiles[displaced_key],label='Selected response + displaced overlaps',color='#346c3c',lw=1.3)
    ax.set(xlabel='Wavelength / nm',ylabel='Peak-normalized emission',xlim=(310,375));ax.legend(frameon=False,fontsize=7)
    fig.savefig(output/'torsional_refinements.pdf');fig.savefig(output/'torsional_refinements.png',dpi=160);plt.close(fig);(output/'matched-comparison.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
