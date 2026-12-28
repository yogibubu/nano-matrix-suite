#!/usr/bin/env python3
"""Render only a qualified, common-energy pyridine spectral comparison."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path)
    args=parser.parse_args();root=args.directory
    status=json.loads((root/'status.json').read_text())
    if status['status']!='SPECTRAL_BASIS_CONVERGENCE_OBSERVED':
        raise ValueError('final export requires completed spectral convergence checks')
    p=dict(np.load(root/'qualified_profiles.npz'));evcm=8065.543937349211
    energy=p['grid_cm']/evcm
    # The common photon-energy prefactor converts the dipole spectral measure
    # to relative absorption. Both curves use the same normalization.
    bare=energy*p['analytic_VG_per_cm'];coupled=energy*p['coupled_per_cm'];normalization=max(bare)
    bare/=normalization;coupled/=normalization
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
        'savefig.facecolor':'white','font.family':'DejaVu Sans'})
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.55),gridspec_kw={'width_ratios':[1.3,1.]})
    for ax in axes:
        ax.plot(energy,bare,color='#666666',lw=1.5,ls='--',label='Vertical gradient, uncoupled')
        ax.plot(energy,coupled,color='#9d2c50',lw=1.65,label='Coupled through A₂')
        ax.set_ylabel('Absorption (common scale)');ax.grid(axis='y',color='.92',lw=.6)
    axes[0].set_xlim(4.,6.35);axes[0].set_ylim(bottom=0)
    axes[0].set_title('Pyridine in vacuum, 300 K',loc='left',fontweight='bold',pad=12)
    low=(energy>=4.15)&(energy<=5.0)
    axes[1].set_xlim(4.15,5.0);axes[1].set_ylim(0,1.08*max(np.max(bare[low]),np.max(coupled[low])))
    axes[1].set_title('Low-energy detail',loc='left',fontsize=11)
    for ax in axes:ax.set_xlabel('Photon energy / eV')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.015),ncol=2,frameon=False,fontsize=10)
    fig.tight_layout(w_pad=1.6,rect=(0,0,1,.91))
    for extension in ('png','pdf','svg'):fig.savefig(root/('pyridine_300K_A2_vs_VG.'+extension),dpi=220,bbox_inches='tight')
    plt.close(fig)
    with (root/'pyridine_300K_A2_vs_VG.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(['energy_ev','uncoupled_VG_common_absorption','A2_coupled_common_absorption','uncoupled_dipole_strength_au2_per_cm','A2_coupled_dipole_strength_au2_per_cm'])
        writer.writerows(zip(energy,bare,coupled,p['analytic_VG_per_cm'],p['coupled_per_cm']))
    metrics={}
    for name,curve in [('uncoupled',p['analytic_VG_per_cm']),('A2_coupled',p['coupled_per_cm'])]:
        density=curve*evcm
        area=float(np.trapz(density,energy));mean=float(np.trapz(energy*density,energy)/area)
        peak=int(np.argmax(energy*density))
        from scipy.signal import find_peaks
        peaks,_=find_peaks(energy*density,prominence=.01*np.max(energy*density))
        metrics[name]=dict(integrated_dipole_strength_au2=area,mean_dipole_weighted_energy_ev=mean,
            strongest_absorption_peak_ev=float(energy[peak]),resolved_absorption_peaks_ev=energy[peaks].tolist())
    (root/'spectral_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':main()
