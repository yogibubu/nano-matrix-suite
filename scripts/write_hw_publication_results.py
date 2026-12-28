"""Typeset final matched electronic-level comparison from saved remote data."""
from pathlib import Path
import argparse,json
import numpy as np
from full_metric_benchmark_common import require_compute_host


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,required=True)
 a=p.parse_args();require_compute_host();base=a.campaign
 h=base/'hybrid_SE_CC_20261121';b=base/'matched_rev_three_parent_20261121';out=h/'publication';out.mkdir(exist_ok=True)
 records={name:{chart:json.loads((root/'perturbative_overtone_closure_20261121'/f'{chart}_HW_closed.json').read_text()) for chart in ('rectilinear','curvilinear')} for name,root in (('hybrid',h),('rev',b))}
 data=json.loads((h/'rotational_extension_20261121/rotational_gap_summary.json').read_text())
 qual=json.loads((h/'rotational_extension_20261121/qualification.json').read_text())
 def row(j,t):return next(r for r in data['rows'] if r['chart']=='curvilinear' and r['upper_J']==j and r['rotor_level']==t and r['gap_shift_cm']==0)
 def amps(r):
  eta=sum(complex(x['real'],x['imag']) for x in r['signed_amplitude_ratio_orders']);ref=np.sqrt(r['band_rotor_reference_D2'])
  assert abs(eta.imag)<1e-10
  return ref,ref*(eta.real-1),ref*eta.real
 lines=[r'\begin{table*}[t]',r'\caption{SE/CC/revDSD overtone lines, $0_{00}\to1_\tau$. Frequencies are in cm$^{-1}$; amplitudes are in $10^{-3}$ D and strengths in $10^{-6}$ D$^2$. The phase makes $M_{\rm ref}>0$; $M=M_{\rm ref}+\Delta M$ and $F_{\rm HW}=S/S_{\rm ref}$. Both lines use the same dressed rotationless-band/uncoupled-rotor normalization. $\Delta M$ contains the complete rotational response, not H31 alone. C values are shown; matched R results are in SI.}',r'\label{tab:fluoro-overtone}',r'\begin{ruledtabular}\begin{tabular}{rrrrrrrrr}',r'$\tau$ & Frequency & $M_{\rm ref}$ & $\Delta M$ & $M$ & $S_{\rm ref}$ & $S$ & $F_{\rm HW}$ & $|M/M_{\rm ref}|$\\']
 for t in (0,1):
  r=row(1,t);ref,delta,total=amps(r)
  lines.append(f"{t} & {r['frequency_cm']:.3f} & {ref*1e3:.5f} & {delta*1e3:.5f} & {total*1e3:.5f} & {r['band_rotor_reference_D2']*1e6:.6f} & {r['strength_D2']*1e6:.6f} & {r['HW_factor']:.5f} & {abs(total/ref):.5f}"+r'\\')
 lines += [r'\end{tabular}\end{ruledtabular}\end{table*}'];(out/'fluoroethylene_overtone_table.tex').write_text('\n'.join(lines)+'\n')
 [928.117419,929.486603,968.7055];exptext=['928.117419(96)','929.486603(84)','968.7055(48)']
 lines=[r'\begin{table}[t]',r'\caption{Rotationless vibrational origins (cm$^{-1}$) from the all-revDSD and SE/CC/revDSD models, using the same four working parents and three-parent resonant block. Experimental entries are coupled effective-Hamiltonian fit parameters, with reported uncertainties, from Ref.~\cite{Tasinato2006}, Table 5. They are not individual line frequencies.}',r'\label{tab:experimental-origins}',r'\begin{ruledtabular}\begin{tabular}{lrrr}',r'State & revDSD & SE/CC/revDSD & Experiment\\']
 for k,(label,i) in enumerate(((r'$\nu_8$',1),(r'$\nu_{10}$',2),(r'$2\nu_9$',3))):
  lines.append(f"{label} & {records['rev']['curvilinear']['rotationless_origins_cm'][i]:.3f} & {records['hybrid']['curvilinear']['rotationless_origins_cm'][i]:.3f} & {exptext[k]}"+r'\\')
 lines += [r'\end{tabular}\end{ruledtabular}\end{table}'];(out/'experimental_origin_table.tex').write_text('\n'.join(lines)+'\n')
 # Complete primary J=1 values, alongside explicit normalization references.
 lines=[r'\section{Final SE/CC/revDSD perturbative molecular results}',r'The primary molecular prediction uses the electronic multilevel model specified below. Four working vibrational parents are retained: $\nu_9$, $\nu_8$, $\nu_{10}$ and $2\nu_9$. The last three form the resonant block. All twelve modes contribute to virtual contractions; stretching excitations remain perturbative. The all-revDSD comparison uses exactly the same parent list and resonance partition, so electronic-level differences are not confounded with a change of model space.',r'\begin{center}\small\begin{tabular}{rrrrrrrr}\toprule',r'Parent & $\tau$ & $\nu_C$ & $S_R$ & $S_C$ & $S_{{\rm ref},C}$ & $F_R$ & $F_C$\\\midrule']
 rr=records['hybrid']['rectilinear']['rows']
 for c in records['hybrid']['curvilinear']['rows']:
  if c.get('lower_level',0)!=0:continue
  r=next(x for x in rr if (x['parent'],x['rotor_level'])==(c['parent'],c['rotor_level']))
  label=[r'$\nu_9$',r'$\nu_8$',r'$\nu_{10}$',r'$2\nu_9$'][c['band']]
  lines.append(f"{label} & {c['rotor_level']} & {c['frequency_cm']:.6f} & {r['strength_D2']:.7g} & {c['strength_D2']:.7g} & {c['band_rotor_reference_D2']:.7g} & {r['HW_factor']:.6f} & {c['HW_factor']:.6f}"+r'\\')
 lines += [r'\bottomrule\end{tabular}\end{center}',r'Frequencies are in cm$^{-1}$ and strengths in D$^2$. The reference includes the zero-angular vibrational mixing. Consequently an amplitude-order decomposition is not a unique split into intrinsic and rotationally borrowed intensity. The main text uses $M_{\rm ref}$ and $\Delta M=M-M_{\rm ref}$ to identify the signed total rotational response. The complete order-zero, one and two amplitudes remain in the machine-readable records and rotational-series table.',f"The matched R/C and gap controls satisfy the unchanged numerical criteria. Across all tested lines and gap controls, the maximum relative strength difference is {qual['maximum_relative_strength_difference']:.3g}, and the maximum frequency difference is {qual['maximum_frequency_difference_cm']:.3g} cm$^{{-1}}$. These are coordinate-consistency checks on the same field."]
 (out/'primary_molecular_results.tex').write_text('\n'.join(lines)+'\n')
 values={};
 for chart in ('rectilinear','curvilinear'):
  q=json.loads((h/f'{chart}_H31.json').read_text());values[chart]=q['H31']
 lines=[r'\subsection{H31 in the electronic multilevel model}',r'The following entries are $\operatorname{Im}\langle\nu_{10}|K_a|2\nu_9\rangle$ in cm$^{-1}$, before second elimination, using the stored phases and the 100 cm$^{-1}$ harmonic retention window. A contact coefficient depends on the coordinate chart and stage. It is not an independently observable contribution to a line intensity.',r'\begin{center}\begin{tabular}{llrrr}\toprule',r'Axis & Chart & Direct & Induced & Sum\\\midrule']
 for i,axis in enumerate(('a','b')):
  for c,label in (('rectilinear','R'),('curvilinear','C')):
   v=values[c];direct=v['bare']['imag'][i];induced=v['induced']['imag'][i]
   lines.append(f"${axis}$ & {label} & {direct:+.6f} & {induced:+.6f} & {direct+induced:+.6f}"+r'\\')
 lines += [r'\bottomrule\end{tabular}\end{center}'];(out/'hybrid_h31_table.tex').write_text('\n'.join(lines)+'\n')
 # Main-text result paragraphs are generated only from qualified final files.
 f0,f1=row(1,0)['HW_factor'],row(1,1)['HW_factor'];f50,f51=row(5,0)['HW_factor'],row(5,1)['HW_factor']
 orig=records['hybrid']['curvilinear']['rotationless_origins_cm'];gap=orig[3]-orig[2]
 text=r'''Vinyl fluoride has measured fundamental, overtone and combination
bands and integrated infrared intensities.\cite{Stoppa2009} More
specifically, high-resolution analysis identifies $2\nu_9$ as a dark
perturber in the $\nu_8/\nu_{10}/\nu_{11}/2\nu_9$
tetrad.\cite{Tasinato2006} A weak state's spectroscopic importance
therefore does not require its own lines to be intense: its couplings
also affect observed bright bands. This makes the twelve-mode molecule
a useful application of microscopic HW and H31 operators.

\input{data/electronic_multilevel_model}

Table~\ref{tab:experimental-origins} compares the calculated rotationless
origins with the experimental fit. The SE/CC/revDSD model improves all
three target origins relative to the all-revDSD control, using identical
retained states and resonance partition. We therefore adopt it as the
preferred molecular prediction. This choice concerns the electronic
field; R and C are equivalent representations of each field.
\input{data/experimental_origin_table}

The three resonant parents are $\nu_8(A')$, $\nu_{10}(A'')$ and
$2\nu_9(A')$. Scalar Fermi mixing is allowed between $\nu_8$ and
$2\nu_9$, but forbidden between $\nu_{10}$ and $2\nu_9$.
The ordinary Coriolis interaction couples $\nu_8/\nu_{10}$, while
H31 supplies a higher-vibrational-order rotational channel for
$\nu_{10}/2\nu_9$. All these contributions enter the same effective
Hamiltonian and dipole. A fourth working parent, $\nu_9$, is eliminated
from the resonant block by the internal perturbative contact. No
additional vibrational parents or stretching ladders are introduced.
The resonant angular block contains nine states at $J=1$ and 33 at $J=5$;
only three vibrational parents are mixed.

To distinguish the physical line strength from its normalization, define
\begin{equation}
 M=M_{\rm ref}+\Delta M,\qquad
 S=|M|^2,\quad S_{\rm ref}=|M_{\rm ref}|^2,\quad
 F_{\rm HW}=S/S_{\rm ref}.
 \label{eq:line-reference}
\end{equation}
Here $M_{\rm ref}$ contracts the dressed zero-angular band vector,
including rotationless mixing, with the uncoupled rotor angular factor
in the same saved endpoint basis. The line phase makes $M_{\rm ref}$
positive. Thus $\Delta M$ is the complete signed rotational correction;
it includes Coriolis, H31, centrifugal and effective-dipole contributions.
It is not an isolated H31 amplitude. Separate perturbative grades
$M^{[0]},M^{[1]},M^{[2]}$ are provided in SI; with resonant state mixing,
$M^{[0]}$ cannot by itself be identified with rotational borrowing.
\input{data/fluoroethylene_overtone_table}

'''
 text+=f"For the two $0_{{00}}\\to1_\\tau$ overtone components, the factors are\n{f0:.5f} and {f1:.5f}, while the absolute strengths are\n{row(1,0)['strength_D2']*1e6:.6f} and {row(1,1)['strength_D2']*1e6:.6f} $\\times10^{{-6}}$ D$^2$.\nThe reference strengths are explicit in Table~\\ref{{tab:fluoro-overtone}}.\nThe rotational correction opposes the reference amplitude for $\\tau=0$\nand reinforces it for $\\tau=1$ [Fig.~\\ref{{fig:physics}}(a)].\nThese are different line modulations, not a several-fold enhancement of\nthe integrated overtone band.\n\n"
 text+=f"The two R-branch sequences start from the lowest rotor level at each\n$J_l$ and correlate with the $J_{{0,J}}$ and $J_{{1,J}}$ upper\nlevels ($J=J_u$). Their factors evolve to {f50:.5f} and {f51:.5f} at $J_u=5$\n[Fig.~\\ref{{fig:physics}}(b,c)]. This rotational dependence is the\nsignature missing from a single $J=1$ comparison.\n\n"
 text+=f"The composite $2\\nu_9-\\nu_{{10}}$ separation is {gap:.2f} cm$^{{-1}}$,\ncompared with 39.22 cm$^{{-1}}$ from the experimental fitted origins.\nFigure~\\ref{{fig:physics}}(d) varies this diagonal separation by\n$\\pm2$ and $\\pm5$ cm$^{{-1}}$, and includes the independent CC and\nexperimental energy-gap controls, with effective couplings and dipole\nheld fixed. The suppression/enhancement pattern persists over these\ncontrols; the numerical factors depend on the gap. This is a bounded\nsensitivity analysis rather than a statistical PES uncertainty.\nThe fitted energies test the spectral placement; they do not validate\nabsolute intensities of these individual low-$J$ overtone lines.\nMeasured integrated band intensities are a different observable.\n\n"
 text+=r'''The R/C comparison tests implementation consistency on each common
field. The two representations use a jointly transported Hamiltonian and
dipole and pass the unchanged amplitude, frequency and HW criteria
reported in SI. The numerical work thus separates electronic-level
sensitivity from coordinate covariance. H31 direct and induced
coefficients are tabulated in SI at a specified contact stage; the
observable line response combines them with the other HW mechanisms.
'''
 (out/'main_molecular_results.tex').write_text(text)
 (out/'publication_values.json').write_text(json.dumps(dict(origins=orig,J1=[row(1,t) for t in (0,1)],J5=[row(5,t) for t in (0,1)],qualification=qual),indent=2)+'\n')
 print('PUBLICATION_TABLES_READY',flush=True)

if __name__=='__main__':main()
