"""Publication figure from completed S2 conditional-bath basis controls."""
import json
from pathlib import Path
import socket
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028/complete-conditional-bath-v4')


def main():
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    report=json.loads((ROOT/'basis-convergence.json').read_text())
    optical=json.loads((ROOT/'optical-bath6-basis-weighted-q6-E4000-v1/result.json').read_text())
    line=optical['cases'][0]
    controls=[c for c in report['controls'] if c['control']!='full-shell-3-to-4']
    if report['pending_controls'] or not all(c['passed'] for c in controls):
        raise ValueError('Completed passing final controls required')
    out=ROOT/'publication-v1';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'ps.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.45),layout='constrained',
        gridspec_kw={'width_ratios':[1.08,1]})
    positions=np.array(line['line_wavenumbers_cm']);x=positions-positions[0]
    for key,color,marker,offset in [('FC','#658c56','s',-1.7),('HT','#cf8532','^',0),
            ('FCHT','#285f8e','o',1.7)]:
        y=np.array(line['strengths'][key])*1e5
        axes[0].vlines(x+offset,0,y,color=color,lw=1.2)
        axes[0].scatter(x+offset,y,s=24,c=color,marker=marker,label='FC+HT' if key=='FCHT' else key,zorder=3)
    axes[0].set(xlabel=r'Energy from lowest line / cm$^{-1}$',
        ylabel=r'Dipole strength / $10^{-5}$ a.u.$^2$',xlim=(-18,420),ylim=(0,2.62))
    for i,value in enumerate(x):
        axes[0].annotate(str(i),(value,2.48),xytext=(-5 if i==1 else 5 if i==2 else 0,0),
            textcoords='offset points',ha='center',fontsize=8)
    axes[0].legend(frameon=False,ncol=1,fontsize=8,loc='center left',bbox_to_anchor=(.03,.65))
    axes[0].set_title('(a) Four low absorption bands',loc='left',fontsize=10)
    energy=np.array([max(abs(np.array(c['absolute_line_changes_cm']))) for c in controls])
    strength=np.array([max(abs(np.array(c['relative_FCHT_strength_changes'])))/.01 for c in controls])
    labels=['Primitive /\nquadrature','Contracted\n24 to 32','Add\n5 quanta','5 to 6\nquanta','3000 to\n4000 cm$^{-1}$']
    z=np.arange(len(controls))
    axes[1].semilogy(z,energy,'o-',color='#285f8e',lw=1,label=r'Position / 1 cm$^{-1}$')
    axes[1].semilogy(z,strength,'s--',color='#cf8532',lw=1,label='Strength / 1%')
    axes[1].axhline(1,color='.35',lw=.9)
    axes[1].text(.03,.96,'Stopping threshold',transform=axes[1].transAxes,va='bottom',fontsize=8)
    axes[1].set(xticks=z,xticklabels=labels,ylabel='Largest change / stopping threshold',ylim=(1e-5,2),xlim=(-.3,4.3))
    axes[1].tick_params(axis='x',labelsize=7.5)
    axes[1].legend(frameon=False,fontsize=8,loc='lower right')
    axes[1].set_title('(b) Final basis controls',loc='left',fontsize=10)
    for suffix in ('pdf','png'):
        fig.savefig(out/f'4pyrone_s2_anharmonic_low_bands.{suffix}',dpi=200)
    plt.close(fig)
    np.savetxt(out/'four-low-bands.tsv',np.column_stack([np.arange(4),positions,x,
        line['strengths']['FC'],line['strengths']['HT'],line['strengths']['interference'],line['strengths']['FCHT']]),
        delimiter='\t',header='state\twavenumber_cm\tinterval_cm\tFC_au2\tHT_au2\tinterference_au2\tFCHT_au2')
    full=optical['source']['full_initial_strength_components']['total']
    result=dict(four_line_fraction_of_full_strength=line['retained_four_line_strength']/full,
        finite_source_projection_fraction=line['finite_source_projection_strength']/full,
        new_electronic_points=0,new_eigensolves=0,full_spectrum_convergence_claimed=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
