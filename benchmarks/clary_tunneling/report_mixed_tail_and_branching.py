"""Figures from the finite mixed-spectrum and unfitted branching controls."""
from pathlib import Path
import csv,json,subprocess
import numpy as np

def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise RuntimeError('Verified Mac Studio required')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(__file__).resolve().parents[2];mixed=root/'docs/reports/ethane_mixed_tail_20261102';branch=root/'docs/reports/methanol_branching_20261102'
    fit=json.loads((mixed/'fit.json').read_text());data=json.loads((mixed/'rate_summary.json').read_text());T=data['temperatures_K']
    measured=json.loads((branch/'branching.json').read_text())['rows']
    with plt.rc_context({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42}):
        fig,ax=plt.subplots(1,2,figsize=(7.1,2.9),layout='constrained')
        ax[0].bar(['(1,4)','(2,3)'],[r['maximum_held_out_error_cm'] for r in fit['profiles']],color=['#ba7550','#2b8390'])
        ax[0].axhline(10,color='#555555',ls='--',lw=1,label='Energy threshold')
        ax[0].set(title='(a) Withheld mixed energies',xlabel='Selected SAM pair',ylabel='Maximum error / cm$^{-1}$');ax[0].legend(frameon=False,fontsize=8)
        for row in data['pairs']:
            if row['modal_basis_count']!=24:continue
            ax[1].plot(T,100*np.array(row['relative_change_from_separable_reference'])[0],'-o',ms=3,label=f"{row['levels_per_mode']} levels / mode")
        ax[1].set(title='(b) Qualified pair (2,3)',xlabel='Temperature / K',ylabel='Complete rate change / %');ax[1].legend(frameon=False,fontsize=8)
        fig.savefig(mixed/'mixed_pair_controls.pdf');fig.savefig(mixed/'mixed_pair_controls.png',dpi=200);plt.close(fig)
        rows=[r for r in csv.DictReader((root/'docs/reports/chemical_master_equation_20261101/Calibrated_298K/rates_Ar.csv').open()) if float(r['pressure_bar'])==1.]
        T=np.array([float(r['T_K']) for r in rows]);CH=np.array([float(r['k_CH_cm3_molecule_s']) for r in rows]);OH=np.array([float(r['k_OH_cm3_molecule_s']) for r in rows]);total=CH+OH
        fig,ax=plt.subplots(1,2,figsize=(7.1,3.1),layout='constrained')
        for y,c,l in [(total,'#263e50','Total'),(CH,'#1d7892','C–H abstraction'),(OH,'#b84d32','O–H abstraction')]:ax[0].semilogy(T,y/1e-12,'-o',ms=3,color=c,label=l)
        ax[0].errorbar([298],[.95],yerr=[.05],fmt='D',ms=5,mfc='white',mec='#222222',ecolor='#222222',label='298 K calibration target')
        ax[0].set(title='(a) Channel and total rates',xlabel='Temperature / K',ylabel='$k$ / ($10^{-12}$ cm$^3$ molecule$^{-1}$ s$^{-1}$)');ax[0].legend(frameon=False,fontsize=7)
        ax[1].plot(T,100*CH/total,'-o',color='#1d7892',ms=3,label='CH$_2$OH + H$_2$O')
        ax[1].plot(T,100*OH/total,'-s',color='#b84d32',ms=3,label='CH$_3$O + H$_2$O')
        ax[1].errorbar([r['temperature_K'] for r in measured],[100*r['measured_fraction'] for r in measured],yerr=[100*r['reported_uncertainty'] for r in measured],fmt='D',ms=5,color='#5d477c',mfc='white',label='Measured CH$_3$O fraction')
        ax[1].plot([393],[100*measured[1]['CH3O_fraction']],'s',color='#b84d32',ms=4)
        ax[1].set(title='(b) Product branching',xlabel='Temperature / K',ylabel='Product fraction / %',ylim=(0,100));ax[1].legend(frameon=False,fontsize=7,loc='center right')
        fig.savefig(branch/'methanol_rates_branching.pdf');fig.savefig(branch/'methanol_rates_branching.png',dpi=200);plt.close(fig)

if __name__=='__main__':main()
