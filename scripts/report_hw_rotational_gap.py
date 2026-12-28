"""Plot and typeset saved perturbative rotation/gap controls; no new field."""
from pathlib import Path
import argparse,json
import numpy as np
from full_metric_benchmark_common import require_compute_host


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True);p.add_argument('--retained-ablation',type=Path);p.add_argument('--figure-only',action='store_true');p.add_argument('--omit-legacy-CC-gap',action='store_true')
 a=p.parse_args();require_compute_host();root=a.directory
 d=json.loads((root/'rotational_gap_summary.json').read_text());rows=[r for r in d['rows'] if not (a.omit_legacy_CC_gap and r.get('CC_gap_control',False))]
 model=json.loads((root/'J1/curvilinear_physical_closed.json').read_text())
 parents_per_block=max(map(len,model.get('upper_parent_blocks',[[0],[1],[2,3]])))
 def selected(ju,tau,shift=0.,chart='curvilinear'):
  return next(r for r in rows if r['upper_J']==ju and r['rotor_level']==tau and r['chart']==chart and abs(r['gap_shift_cm']-shift)<1e-9)
 def reference_response(r):
  ratio=sum(complex(x['real'],x['imag']) for x in r['signed_amplitude_ratio_orders'])
  ref=np.sqrt(r['band_rotor_reference_D2'])
  return ref,ref*(ratio-1),ref*ratio
 def amplitudes(r):
  v=np.array([complex(x['real'],x['imag']) for x in r['signed_amplitude_orders']])
  v*=np.exp(-1j*np.angle(v[1]));assert max(abs(v.imag))<1e-10
  return v.real
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
 fig,axs=plt.subplots(2,2,figsize=(7.1,4.8),layout='constrained')
 colors=('#2274A5','#C04C30');js=np.arange(1,6)
 for t,c in enumerate(colors):
  ref,delta,total=reference_response(selected(1,t))
  assert abs(delta.imag)<1e-10 and abs(total.imag)<1e-10
  axs[0,0].bar(np.arange(3)+(t-.5)*.32,np.array([ref,delta.real,total.real])*1e3,width=.30,color=c,label=rf'$\tau={t}$',alpha=.85)
  vals=[reference_response(selected(int(j),t)) for j in js]
  axs[0,1].plot(js,[v[1].real*1e3 for v in vals],'o-',color=c,label=rf'$\Delta M,\ \tau={t}$')
  axs[0,1].plot(js,[v[0]*1e3 for v in vals],'--',color=c,label=rf'$M_{{\rm ref}},\ \tau={t}$')
  axs[1,0].plot(js,[selected(int(j),t)['HW_factor'] for j in js],'o-',color=c,label=rf'$\tau={t}$')
  gr=sorted([r for r in rows if r['chart']=='curvilinear' and r['upper_J']==1 and r['rotor_level']==t],key=lambda r:r['nominal_gap_control_cm'])
  axs[1,1].plot([r['nominal_gap_control_cm'] for r in gr],[r['strength_D2']*1e7 for r in gr],'o-',color=c,label=rf'$\tau={t}$')
 axs[0,0].set(xticks=range(3),xticklabels=[r'$M_{\rm ref}$',r'$\Delta M$','Total'],ylabel=r'Amplitude ($10^{-3}$ D)',title='(a) Interference at $J_u=1$');axs[0,0].axhline(0,color='.5',lw=.7);axs[0,0].legend(frameon=False)
 axs[0,1].set(xlabel=r'$J_u=J_l+1$',ylabel=r'Amplitude ($10^{-3}$ D)',title='(b) Reference and rotational correction',xticks=js);axs[0,1].axhline(0,color='.5',lw=.7);axs[0,1].legend(frameon=False,ncol=2,fontsize=7)
 axs[1,0].set(xlabel=r'$J_u=J_l+1$',ylabel=r'$F_{\rm HW}=S/S_{\rm ref}$',title='(c) Resolved rotational modulation',xticks=js);axs[1,0].axhline(1,color='.5',lw=.7);axs[1,0].legend(frameon=False)
 axs[1,1].set(xlabel=r'Overtone–fundamental gap (cm$^{-1}$)',ylabel=r'Strength ($10^{-7}$ D$^2$)',title='(d) Gap sensitivity at $J_u=1$')
 axs[1,1].axvline(d['nominal_gap_cm'],color='.4',ls=':',lw=1,label='Calculated gap');axs[1,1].axvline(d['experimental_gap_cm'],color='.4',ls='--',lw=1,label='Fitted experimental gap');
 if not a.omit_legacy_CC_gap:axs[1,1].axvline(d['CC_reference']['derived_gap_cm'],color='.5',ls='-.',lw=1,label='CC energy-gap control')
 axs[1,1].legend(frameon=False,fontsize=6.5)
 if a.retained_ablation:
  ab=json.loads(a.retained_ablation.read_text())['rows']
  for t,ax in enumerate((axs[0,1],axs[1,0])):
   ax.clear();ax.spines[['top','right']].set_visible(False)
   for variant,label,style in (('full','Full','o-'),('off','Off','s--'),('induced_only','Induced only','^:')):
    ys=[next(r['HW_factor'] for r in ab if r['upper_J']==int(j) and r['rotor_level']==t and r['variant']==variant) for j in js]
    ax.plot(js,ys,style,label=label,lw=1.4,ms=4)
   ax.axhline(1,color='.6',lw=.7)
   ax.set(xlabel=r'$J_u=J_l+1$',ylabel=r'$F_{\rm HW}=S/S_{\rm ref}$',xticks=js,title=f"({'b' if t==0 else 'c'}) Retained Coriolis mixing, $\\tau={t}$")
   ax.legend(frameon=False,fontsize=7)
 fig.savefig(root/'rotational_gap_results.pdf');fig.savefig(root/'rotational_gap_results.png',dpi=180)
 if a.figure_only:return
 lines=[r'\section{Rotational series, normalization and gap sensitivity}',
 r'The eight additional calculations use the unchanged four upper vibrational parents, all twelve virtual modes and the existing order-two Hamiltonian/dipole dressing. The completed $J_l=0\to J_u=1$ and Cartesian zero-angular references are reused. The extension comprises $J_l=1,\ldots,4\to J_u=2,\ldots,5$ in R and C coordinates. Stretching excitations remain perturbative. Angular multiplicity increases to eleven functions per parent, but the vibrational space is unchanged. Only the declared resonant parent blocks are coupled; external occupations are never diagonalized.',
 r'The lower rotational level is the lowest-energy level of each $J_l$ manifold. The two upper components are assigned by maximum overlap to levels $\tau=0,1$ of the uncoupled dressed overtone rotor, not by sorting the coupled eigenline strengths. For this near-prolate rotor the sequences correlate with $J_{0,J}$ and $J_{1,J}$. The line reference is obtained by contracting the same zero-angular dressed vector with the uncoupled rotor direction cosines. No Boltzmann, frequency, isotopic-abundance or partition-function multiplier is included in $S$ or $S_{\rm ref}$.',
 r'For each line the phase is chosen to make $M^{[1]}$ real and positive; the displayed sign of $M^{[0]}$ therefore identifies its interference with the first-order response. In a resonant model $M^{[0]}$ can contain rotationless Fermi borrowing as well as rotational borrowing; it is not an isolated H31 contribution. Separate amplitude-order components depend on the effective-operator convention; only their coherent sum gives the line strength.',
 r'\begin{center}\small',r'\begin{tabular}{rrrrrrrrr}\toprule',r'$J_u$ & $\tau$ & $\nu_C$ & $M_C^{[0]}$ & $M_C^{[1]}$ & $S_{{\rm ref},C}$ & $S_C$ & $F_C$ & $F_R$\\\midrule']
 for j in range(1,6):
  for t in (0,1):
   c=selected(j,t);r=selected(j,t,chart='rectilinear');v=amplitudes(c)
   lines.append(f"{j} & {t} & {c['frequency_cm']:.5f} & {v[0]*1e3:.5f} & {v[1]*1e3:.5f} & {c['band_rotor_reference_D2']*1e7:.5f} & {c['strength_D2']*1e7:.5f} & {c['HW_factor']:.6f} & {r['HW_factor']:.6f}"+r'\\')
 lines += [r'\bottomrule\end{tabular}\end{center}',r'Frequencies are in cm$^{-1}$, amplitudes in $10^{-3}$ D and strengths in $10^{-7}$ D$^2$. Complete amplitude orders and matched-coordinate checks are supplied in \texttt{rotational\_gap\_summary.json}.',
 r'\subsection{Sensitivity to the overtone--fundamental separation}',
 r'The gap control adds $\delta P_{2\nu_9}$ to the already dressed small retained Hamiltonian. It holds all effective off-diagonal couplings, rotational tensors, dipole operators and reference band vectors fixed. Thus it isolates the response to one diagonal energy separation without reacquiring a surface or re-expanding the retained vibrational space. It is not a recalculation of every virtual denominator at a different electronic level and does not define a statistical PES uncertainty.',
 f"The nominal gap is {d['nominal_gap_cm']:.6f} cm$^{{-1}}$. Shifts of $-5,-2,0,+2,+5$ cm$^{{-1}}$ are sampled, together with the fitted experimental gap {d['experimental_gap_cm']:.6f} cm$^{{-1}}$ from Ref.~\\cite{{Tasinato2006}}. That additional point changes the gap only; it does not turn the fixed ab initio operators into an experimentally validated line-intensity model.",
 r'The independent CC energy-gap control uses the reported $\nu_9=480.4$, $\nu_{10}=930.2$ and $x_{99}=1.3$ cm$^{-1}$, yielding $E(2\nu_9)-E(0)=2\nu_9+2x_{99}\simeq963.4$ and a gap of approximately 33.2 cm$^{-1}$.\cite{TasinatoThesis2010} This supplies an energy sensitivity point from another electronic level; the original effective couplings and dipole remain fixed.',
 r'\begin{center}\begin{tabular}{rrrrrr}\toprule',r'$\Delta$ (cm$^{-1}$) & $S_0$ & $F_0$ & $S_1$ & $F_1$ & Gap choice\\\midrule']
 for shift in sorted(set(r['gap_shift_cm'] for r in rows)):
  x,y=(selected(1,t,shift) for t in (0,1));label='Experimental' if x['experimental_gap_control'] else 'CC' if x['CC_gap_control'] else 'Sensitivity'
  if shift==0:label='Calculated'
  lines.append(f"{x['nominal_gap_control_cm']:.6f} & {x['strength_D2']*1e7:.5f} & {x['HW_factor']:.6f} & {y['strength_D2']*1e7:.5f} & {y['HW_factor']:.6f} & {label}"+r'\\')
 lines += [r'\bottomrule\end{tabular}\end{center}',r'Strength units are $10^{-7}$ D$^2$. Absolute overtone-line intensities matching these two low-$J$ transitions were not available in the retrieved experimental tables. Integrated band intensities from Ref.~\cite{Stoppa2009} describe a different observable and are not substituted for individual line strengths. The experimental origins are parameters of a coupled effective-Hamiltonian fit, so contact conventions and correlations also matter in a quantitative parameter comparison.']
 if a.omit_legacy_CC_gap:lines=[line for line in lines if not line.startswith('The independent CC energy-gap control')]
 lines.insert(2,f'The largest resonant block contains {parents_per_block} vibrational parents and at most {parents_per_block*11} angular states at $J_u=5$. This changes angular multiplicity, not the four-parent vibrational working space.')
 (root/'rotational_gap_results.tex').write_text('\n'.join(lines)+'\n')
 print(json.dumps(dict(nominal_gap_cm=d['nominal_gap_cm'],experimental_gap_cm=d['experimental_gap_cm'],J_series=[selected(j,t) for j in range(1,6) for t in (0,1)],gap_J1=[r for r in rows if r['chart']=='curvilinear' and r['upper_J']==1]),indent=2))

if __name__=='__main__':main()
