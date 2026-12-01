"""Plot the existing five-target harmonic/VPT2 qualification without new QC."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent


def main():
    data=json.loads((ROOT/'qualification.json').read_text())
    result=data['result']
    orders=np.asarray(result['photon_energy_orders_cm'])
    harmonic=orders[:,0]
    anharmonic=np.asarray(result['wavenumbers_cm'])
    harmonic_strength=np.asarray(result['strength_orders_au2'])[:,0]
    anharmonic_strength=np.asarray(result['strengths_au2'])
    occupations=np.asarray(result['final_quanta'])
    vacuum=np.flatnonzero(np.all(occupations==0,axis=1))[0]
    reference=harmonic[vacuum]
    x=np.linspace(-250.,3850.,20501)
    fwhm=100.;sigma=fwhm/(2*np.sqrt(2*np.log(2)))
    def spectrum(positions,strengths):
        return np.exp(-.5*((x[:,None]-(positions-reference))/sigma)**2)@strengths/(sigma*np.sqrt(2*np.pi))
    y_harm=spectrum(harmonic,harmonic_strength)
    y_anh=spectrum(anharmonic,anharmonic_strength)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
        'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,1,figsize=(10.6,7.8),height_ratios=[1.3,1.],gridspec_kw={'hspace':.37})
    blue='#2166AC';orange='#C85B12'
    for ax in axes:
        ax.plot(x,y_harm,color=blue,lw=2,label='Armonico')
        ax.plot(x,y_anh,color=orange,lw=2,ls='--',label='Anarmonico VPT2 · ordine 2')
        ax.axhline(0,color='#555555',lw=.65)
        ax.grid(axis='y',color='#E3E6E8',lw=.7)
        ax.set_ylabel('Densità Franck–Condon (cm)')
        ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0),useMathText=True)
    axes[0].set_xlim(-250,3850)
    axes[0].set_ylim(0,max(y_harm.max(),y_anh.max())*1.22)
    axes[0].legend(loc='upper right',frameon=False)
    axes[0].set_title('H₂O → H₂O⁺  |  spettro vibronico di ionizzazione',loc='left',weight='bold',pad=15)
    axes[0].annotate('0–0',xy=(anharmonic[vacuum]-reference,y_anh.max()),
        xytext=(80,y_anh.max()*1.08),fontsize=11,color=orange)
    axes[0].text(.98,.57,'B3LYP/6-31+G* · GDV / SATI\nT = 0 K · Gaussiana FWHM = 100 cm⁻¹\nScala assoluta, senza rinormalizzazione',
        transform=axes[0].transAxes,ha='right',va='top',fontsize=10,color='#3E4952',linespacing=1.6)
    axes[1].set_xlim(1100,3650)
    live=(x>=1100)&(x<=3650)
    axes[1].set_ylim(0,max(y_harm[live].max(),y_anh[live].max())*1.27)
    axes[1].set_title('Dettaglio delle bande vibrazionali',loc='left',fontsize=12,pad=12)
    labels={(1,0,0):'100 · flessione',(0,1,0):'010 · stretch simmetrico',(2,0,0):'200 · overtone della flessione'}
    for index,state in enumerate(map(tuple,occupations.tolist())):
        if state not in labels:continue
        center=anharmonic[index]-reference
        height=anharmonic_strength[index]/(sigma*np.sqrt(2*np.pi))
        axes[1].annotate(labels[state],xy=(center,height),xytext=(center,height+axes[1].get_ylim()[1]*.11),
            ha='center',fontsize=9,color=orange,arrowprops={'arrowstyle':'-','color':orange,'lw':.7})
    axes[1].set_xlabel('Energia vibronica rispetto all’origine armonica (cm⁻¹)',labelpad=12)
    shift=anharmonic[vacuum]-reference
    fig.text(.10,.035,f'Cinque stati finali del test: 000, 100, 010, 001, 200; 001 è proibita per simmetria.  ΔE₀₀(VPT2 − armonico) = {shift:+.2f} cm⁻¹.',fontsize=9,color='#3E4952')
    fig.text(.10,.012,'Potenziale quartico rettilineo; contributi cinetici rovibrazionali esclusi. Lo spazio finale rappresentato è parziale.',fontsize=9,color='#3E4952')
    fig.subplots_adjust(left=.10,right=.97,bottom=.135,top=.91)
    output=ROOT/'figures';output.mkdir(exist_ok=True)
    fig.savefig(output/'harmonic_vs_vpt2.png',dpi=200,facecolor='white')
    fig.savefig(output/'harmonic_vs_vpt2.svg',facecolor='white')
    plt.close(fig)
    np.savetxt(output/'harmonic_vs_vpt2.dat',np.column_stack([x,y_harm,y_anh]),
        header='energy_relative_harmonic_origin_cm-1 harmonic_FC_density_cm strict_VPT2_FC_density_cm; FWHM=100 cm-1; no renormalization')
    print(json.dumps({'origin_shift_cm':float(shift),'harmonic_retained_FC':float(harmonic_strength.sum()),
        'VPT2_retained_FC':float(anharmonic_strength.sum()),'final_states':occupations.tolist(),
        'files':['figures/harmonic_vs_vpt2.png','figures/harmonic_vs_vpt2.svg','figures/harmonic_vs_vpt2.dat']}))


if __name__=='__main__':main()
