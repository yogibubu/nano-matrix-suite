"""Figures and explicit-scope IR tables from saved remote calculations."""
import argparse
import json
import os
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--literature-text',type=Path,required=True)
    p.add_argument('--harmonic-comparison',type=Path,required=True)
    a=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR
    import re
    a.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.labelsize':12})
    text=a.literature_text.read_text()
    literature={}
    for name,table in [('Ia',4),('Ib',5),('Ic',6)]:
        section=text.split(f'Table S{table}:')[1].split('a Harmonic')[0]
        rows=[]
        for line in section.splitlines():
            match=re.match(r'\s*(?:S\d+\s+)?ν(\d+)\s+(.*)',line)
            if not match:continue
            number=int(match[1]);body=re.split(r'\s+ν\d+\s*\(',match[2])[0]
            nums=[float(v) for v in re.findall(r'-?\d+(?:\.\d+)?',body)]
            if len(nums)==20:
                rows.append(dict(spectroscopic_mode=number,harmonic_cm=nums[12],
                    frequency_cm=nums[-4],intensity_km_mol=nums[-3]))
        if len(rows)<12:raise ValueError('Incomplete published fundamental table')
        literature[name]=rows
    # Published Table 2: unscaled RD fundamentals, not the DAT epsilon ordinate.
    literature['FAM']=[dict(spectroscopic_mode=i,frequency_cm=f,intensity_km_mol=v)
        for i,f,v in [(1,3587,46),(2,3460,38),(3,2866,67),(4,1752,400),
            (5,1577,40),(6,1393,5),(7,1259,97),(8,1038,6),(9,565,10),
            (10,1028,3),(11,600,13)]]
    spectra={name:json.loads((a.root/f'results/{name}_v3/spectrum.json').read_text())
        for name in ('FAM','FAM_3LAM','H2O','Ia','Ib','Ic')}
    active_path=Path('/Users/vincenzobarone/morpheus_fam/FAM_root_cause_20261024/DVR_three_H/adiabatic_3D/isotopes/parent/Sbig_k4/IR_active.json')
    active=json.loads(active_path.read_text())
    dvr=[dict(state=i+1,frequency_cm=float(f),strength_au2=float(s),
        intensity_km_mol=float(IR_TRANSITION_FACTOR*f*s))
        for i,(f,s) in enumerate(zip(active['gaps_cm'],active['strengths_au2']))]
    (a.output/'FAM_DVR_bands.json').write_text(json.dumps(dict(source=str(active_path),
        scope=active['scope'],IR_transition_factor=IR_TRANSITION_FACTOR,lines=dvr),indent=2)+'\n')
    (a.output/'published_RD_fundamentals.json').write_text(json.dumps(dict(
        source_doi='10.1021/acs.jpca.6c02029',tables='2 and S4-S6',
        source_units='cm^-1 and km/mol',rows=literature),indent=2)+'\n')
    def broaden(grid,lines):
        sigma=1/np.sqrt(2*np.log(2));y=np.zeros_like(grid)
        for l in lines:
            if l['frequency_cm']>0 and l['intensity_km_mol']>=0:
                y+=l['intensity_km_mol']/(sigma*np.sqrt(2*np.pi))*np.exp(-.5*((grid-l['frequency_cm'])/sigma)**2)
        return y
    fig,axes=plt.subplots(1,2,figsize=(10.0,3.8),gridspec_kw={'width_ratios':[1.15,1]})
    fast=spectra['FAM_3LAM']['lines'];combined=fast+dvr
    for ax,limits,title in zip(axes,[(200,1150),(1200,3750)],['(a) Coupled intrinsic motions','(b) Remaining fast-mode block']):
        grid=np.linspace(*limits,12000)
        ours=broaden(grid,combined);old=broaden(grid,literature['FAM']);scale=max(ours.max(),old.max())
        ax.plot(grid,ours/scale,color='#176f94',lw=1.4,label='DVR + fast GVPT2')
        ax.plot(grid,old/scale,color='#bc6b32',lw=1.1,ls='--',label='Published RD-GVPT2')
        ax.set(xlim=limits,ylim=(-.26,1.1),xlabel='Wavenumber / cm$^{-1}$',title=title)
        ax.grid(alpha=.15)
    for frequency,label in [(288.988,'NH$_2$ wag'),(602.393,'torsion'),(1033.3,'HCO oop')]:
        axes[0].plot([frequency,frequency],[-.12,-.04],color='black',lw=1.2)
        axes[0].text(frequency,-.15,label,ha='center',va='top',fontsize=10)
    axes[0].annotate('271.9',xy=(271.915,.99),xytext=(338,.9),arrowprops={'arrowstyle':'-','color':'#176f94'},color='#176f94')
    axes[0].set_ylabel('Relative absorption')
    axes[0].legend(loc='upper right',fontsize=10,frameon=False)
    fig.tight_layout(pad=1.2)
    for extension in ('pdf','png'):fig.savefig(a.output/f'FAM_IR_DVR_comparison.{extension}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(10,7.2),sharex='col')
    experimental={'Ia':[1717,3355,3430,3532,3706],
        'Ic':[1731,3389,3524,3640,3726]}
    experimental['Ib']=[1725,3465,3514,3555,3715]
    for row,name in enumerate(('Ia','Ib','Ic')):
        ours_lines=[line for line in spectra[name]['lines'] if sum(line['state'])==1]
        for col,limits in enumerate(((1650,1790),(3300,3780))):
            ax=axes[row,col];grid=np.linspace(*limits,7000)
            ours=broaden(grid,ours_lines);old=broaden(grid,literature[name]);scale=max(ours.max(),old.max())
            ax.plot(grid,ours/scale,color='#176f94',label='Present fast GVPT2')
            ax.plot(grid,old/scale,color='#bc6b32',ls='--',lw=1.05,label='Published RD-GVPT2')
            for x in experimental[name]:
                if limits[0]<x<limits[1]:ax.plot([x,x],[-.1,-.025],color='black',lw=1.3)
            ax.set(xlim=limits,ylim=(-.14,1.12));ax.grid(alpha=.13)
            if col==0:ax.set_ylabel(name+'\nRelative absorption')
            if row==0:ax.set_title('C=O region' if col==0 else 'N-H and O-H region')
            if row==2:ax.set_xlabel('Wavenumber / cm$^{-1}$')
    axes[0,0].legend(fontsize=10,frameon=False,loc='upper left')
    fig.tight_layout(pad=1.4)
    for extension in ('pdf','png'):fig.savefig(a.output/f'complex_IR_fundamentals.{extension}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    low_table=[r'\begin{table}[H]\centering\small',
        r'\caption{First ten active-space formamide transitions from the ground state. Intensities use the retained DVR transition dipoles; state numbers are energy ranks, not assignments to uncoupled normal modes.}',
        r'\begin{tabular}{rrr}\toprule State & Frequency / cm$^{-1}$ & Intensity / km mol$^{-1}$\\\midrule']
    for row in dvr[:10]:low_table.append(f"{row['state']} & {row['frequency_cm']:.3f} & {row['intensity_km_mol']:.4f} "+r'\\')
    low_table += [r'\bottomrule\end{tabular}\label{tab:IR_FAM_DVR}\end{table}']
    (a.output/'FAM_DVR_table.tex').write_text('\n'.join(low_table)+'\n')
    hl=json.loads(a.harmonic_comparison.read_text())
    table=[r'\begin{table}[H]\centering\small',
        r'\caption{Unscaled harmonic formamide frequencies from VIBFREQ1295 at CCSD(T)(F12*)/cc-pVDZ-F12, compared with the present revDSD reference. Differences are high-level minus revDSD; the original revDSD dynamical model is retained; the fixed-mode substitution below is a sensitivity calculation.}',
        r'\begin{tabular}{rlrrr}\toprule Mode & Description & revDSD & CCSD(T)-F12 & Difference\\\midrule']
    for row in sorted(hl['rows'],key=lambda row:row['mode']):
        table.append(f"{row['mode']} & {row['label']} & {row['revDSD_harmonic_cm']:.2f} & {row['harmonic_cm']:.2f} & {row['delta_omega_cm']:+.2f} "+r'\\')
    table += [r'\bottomrule\end{tabular}\label{tab:IR_highharm}\end{table}']
    (a.output/'FAM_high_harmonic_table.tex').write_text('\n'.join(table)+'\n')
    (a.output/'scope.json').write_text(json.dumps(dict(new_QM=0,
        fast_counts={name:len(v['lines']) for name,v in spectra.items()},
        uncorrected_revDSD=True,high_level_harmonics_applied=False,
        figures='Fundamental comparison for complexes; explicitly separable DVR/fast inventory for FAM',
        published_curve_source='Fundamental intensities from Tables 2,S4-S6; DAT epsilon is not equated to km/mol',
        linewidth='Gaussian HWHM 1 cm^-1; shared intensity normalization per panel',
        experiment='Markers show assigned positions in Ar for complexes and gas for low-frequency FAM; no experimental intensity fitting',
        omitted='Mixed active/fast transition bands and their state-specific coupling shifts'),indent=2)+'\n')
    print('Saved IR figures and tables',a.output,flush=True)


if __name__=='__main__':main()
