"""Publication plot of the saved calibrated rates; no kinetic recomputation."""
from pathlib import Path
import csv
import subprocess


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'], text=True).strip() != 'Mac Studio di Vincenzo':
        raise SystemExit('Verified Mac Studio required')
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(__file__).resolve().parents[2]
    data=root/'docs/reports/chemical_master_equation_20261101/Calibrated_298K/rates_Ar.csv'
    rows=[r for r in csv.DictReader(data.open()) if float(r['pressure_bar'])==1.]
    T=np.array([float(r['T_K']) for r in rows])
    ch=np.array([float(r['k_CH_cm3_molecule_s'])*1e12 for r in rows])
    oh=np.array([float(r['k_OH_cm3_molecule_s'])*1e12 for r in rows])
    total=ch+oh
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'pdf.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.9),layout='constrained',gridspec_kw={'width_ratios':[1.35,1]})
    for y,color,label in [(total,'#263d51','Total'),(ch,'#216b87','C–H abstraction'),(oh,'#a94c38','O–H abstraction')]:
        axes[0].semilogy(T,y,'o-',ms=3.7,lw=1.5,color=color,label=label)
    axes[0].errorbar([298],[.95],yerr=[.05],fmt='D',ms=5,mfc='white',mec='#202020',
        ecolor='#202020',capsize=3,label='298 K calibration target',zorder=8)
    axes[0].set(xlabel='Temperature / K',ylabel='$k$ / ($10^{-12}$ cm$^3$ molecule$^{-1}$ s$^{-1}$)',
                title='(a) Channel and total rates')
    axes[0].legend(frameon=False,fontsize=8,loc='upper left')
    axes[0].set_ylim(.04,12)
    axes[1].plot(T,100*ch/total,'o-',color='#216b87',ms=4,label='CH$_2$OH + H$_2$O')
    axes[1].plot(T,100*oh/total,'s-',color='#a94c38',ms=4,label='CH$_3$O + H$_2$O')
    axes[1].set(xlabel='Temperature / K',ylabel='Product fraction / %',ylim=(0,100),
                title='(b) Product branching')
    axes[1].legend(frameon=False,fontsize=8,loc='center right')
    for ax in axes:
        ax.set_xticks([200,300,400,500,600])
        ax.tick_params(direction='out',length=3)
    output=root/'docs/papers/figures/sct_sctst';output.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','png','jpg'):
        fig.savefig(output/('methanol_final_rates.'+ext),dpi=300)


if __name__=='__main__':
    main()
