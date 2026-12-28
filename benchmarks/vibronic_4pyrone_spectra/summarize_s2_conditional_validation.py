"""Archive the finite S2 cutoff comparison and plot the four selected lines."""
import hashlib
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
    out=ROOT/'summary-v1';out.mkdir(exist_ok=True)
    p3=ROOT/'optical-bath3-v1/result.json';p4=ROOT/'optical-bath4-warm-v1/result.json'
    r3,r4=[json.loads(p.read_text()) for p in (p3,p4)]
    a=next(c for c in r3['cases'] if c['checkpoint']=='active24-bath3.npz');b=r4['cases'][0]
    e3,e4=[np.array(c['energies_cm']) for c in (a,b)]
    s3,s4=[np.array(c['strengths']['FCHT']) for c in (a,b)]
    rel=(s4-s3)/s3;g3=e3-e3[0];g4=e4-e4[0]
    n3=ROOT/'variational-v1/active24-bath3.npz';n4=ROOT/'variational-warm-v1/active24-bath4.npz'
    z3,z4=[np.load(p) for p in (n3,n4)]
    lookup={tuple(w):i for i,w in enumerate(z4['bath_occupations'])}
    indices=[lookup[tuple(w)] for w in z3['bath_occupations']]
    u3=z3['vectors'].reshape(24,-1,4);u4=z4['vectors'].reshape(24,-1,4)[:,indices]
    u3=np.einsum('ab,bnk->ank',z4['inversion_basis'].T@z3['inversion_basis'],u3)
    overlap=abs(u3.reshape(-1,4).T@u4.reshape(-1,4))
    full=r4['source']['full_initial_strength_components']['total']
    errors={str(q):max(max(c['reference'][-1]['component_strength_errors_over_retained_FCHT'].values())
        for c in r['cases']) for q,r in ((3,r3),(4,r4))}
    result=dict(host=socket.getfqdn(),matched_inversion_states=24,
        excitation_energies_bath3_cm=g3.tolist(),excitation_energies_bath4_cm=g4.tolist(),
        excitation_energy_changes_cm=(g4-g3).tolist(),absolute_line_shifts_cm=(e4-e3).tolist(),
        FCHT_strengths_bath3_au2=s3.tolist(),FCHT_strengths_bath4_au2=s4.tolist(),
        relative_FCHT_strength_changes=rel.tolist(),absolute_state_overlap_matrix=overlap.tolist(),
        maximum_component_transfer_errors=errors,
        four_line_fraction_of_full_strength=float(sum(s4)/full),
        finite_source_projection_fraction=float(b['finite_source_projection_strength']/full),
        coefficient_transfer_qualified=True,
        excitation_basis_change_below_1cm=bool(max(abs(g4-g3))<1),
        intensity_basis_change_below_1percent=bool(max(abs(rel))<.01),
        full_spectrum_convergence_claimed=False,
        new_electronic_points=0,new_nuclear_eigensolves=0,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (p3,p4,n3,n4)})
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    np.savetxt(out/'four-lines.tsv',np.column_stack([np.arange(4),g3,g4,s3,s4,100*rel]),
        delimiter='\t',header='state\tgap_bath3_cm\tgap_bath4_cm\tFCHT_bath3_au2\tFCHT_bath4_au2\tchange_percent')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'ps.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(8.3,3.3),gridspec_kw={'width_ratios':[1.55,1]},layout='constrained')
    colors=('#27628e','#c15319');origin=b['line_wavenumbers_cm'][0]
    for values,heights,color,label,marker in (
            (np.array(a['line_wavenumbers_cm'])-origin,s3,colors[0],'Bath cutoff 3','o'),
            (np.array(b['line_wavenumbers_cm'])-origin,s4,colors[1],'Bath cutoff 4','x')):
        axes[0].vlines(values,0,heights/1e-5,color=color,lw=1.3,alpha=.8)
        axes[0].scatter(values,heights/1e-5,c=color,marker=marker,s=35,label=label,zorder=3)
    axes[0].set(xlabel=r'Energy from cutoff-4 origin / cm$^{-1}$',
        ylabel=r'FC+HT strength / $10^{-5}$ a.u.$^2$',xlim=(-15,425),ylim=(0,2.65))
    axes[0].legend(frameon=False,fontsize=9,loc='upper right');axes[0].set_title('(a) Four selected absorption lines',loc='left',fontsize=10)
    axes[1].axhline(0,color='.4',lw=.8)
    axes[1].vlines(np.arange(4),0,100*rel,color=colors[1],lw=1.4)
    axes[1].scatter(np.arange(4),100*rel,c=colors[1],s=28)
    for i,value in enumerate(100*rel):
        axes[1].annotate(f'{value:+.3f}%',(i,value),xytext=(0,8 if value>=0 else -14),
            textcoords='offset points',ha='center',fontsize=8)
    axes[1].set(xlabel='Accepting state (energy order)',ylabel='Strength change, cutoff 3 to 4 / %',
        xticks=np.arange(4),xlim=(-.5,3.5),ylim=(-2.25,.5))
    axes[1].set_title('(b) Transverse cutoff sensitivity',loc='left',fontsize=10)
    fig.savefig(out/'4pyrone_s2_conditional_validation.pdf')
    fig.savefig(out/'4pyrone_s2_conditional_validation.png',dpi=180)
    plt.close(fig)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
