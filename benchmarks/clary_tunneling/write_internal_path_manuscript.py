"""Refresh the standalone molecular results block from saved numerical evidence."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'docs/reports/clary_applications_20261024'
PAPER=ROOT/'docs/papers/sct_sctst_SI.tex'
START='% BEGIN VALIDATED HCH4 INTERNAL SURFACE RESULTS'
END='% END VALIDATED HCH4 INTERNAL SURFACE RESULTS'


def run():
    data=json.loads((REPORT/'h_ch4_molecular_rates_internal.json').read_text())
    checks=json.loads((REPORT/'h_ch4_internal_path_validation.json').read_text())
    rows=sorted(data['IRC'],key=lambda r:r['arc_A_sqrt_amu'])
    def coords(key):
        return ' '.join(f"({r['arc_A_sqrt_amu']:.4f},{min(r[key]):.5f})" for r in rows)
    block=r'''\subsection{Molecular evidence for internal transverse surfaces: H + CH$_4$}

We examined the CBE2009 potential for \ce{H + CH4 -> H2 + CH3},\cite{Corchado2009}
using its archived POTLIB implementation without altering its parameters.
The classical forward barrier is 15.01428 kcal mol$^{-1}$ and the saddle has
one unstable frequency of approximately $1488.06i$ cm$^{-1}$.
The physical IRC is integrated in mass-weighted Cartesian coordinates with
an adaptive eighth-order DOP853 scheme. The displacement from the saddle is
0.01 \AA\,amu$^{1/2}$; each branch extends a further 4.0 \AA\,amu$^{1/2}$.
Vibrations are evaluated at 17 points per branch. This is a finite molecular
path test, not an asymptotically converged SCT rate calculation.

For the transverse calculation we construct a regular, nonredundant
12-coordinate valence chart. Its radial variables distinguish the breaking
C--H bond from the forming H--H bond; spectator bonds define a body frame
and nonsingular angular coordinates even when the reactive C--H--H atoms
are collinear. This application uses an explicitly specified molecular
chart, rather than an automatically generated ESALC-I chart. Translations
and rotations are removed from its kinetic metric before projecting out
the reactive direction. For a Cartesian reconstruction $\bm x(\bm q)$,
$J_{ia}=\partial x_i/\partial q_a$, the partial potential Hessian is
\begin{equation}
 F^{(q)}_{ab}=\sum_{ij}J_{ia}F^{(x)}_{ij}J_{jb}
 +\sum_i\frac{\partial V}{\partial x_i}
             \frac{\partial^2x_i}{\partial q_a\partial q_b}.
 \label{eq:moleculargradientcurvature}
\end{equation}
We obtain this Hessian by directly differentiating $V[\bm x(\bm q)]$ and
independently verify the chain rule with Cartesian derivatives. If
$D=P_{\rm vib}M^{1/2}J$, where $P_{\rm vib}$ removes rigid motions, the
internal kinetic metric is $g=D^TD$. With $U$ an orthonormal basis
perpendicular to $g^{-1/2}\nabla_q V$, the transverse squared frequencies
are proportional to the eigenvalues of
\begin{equation}
 U^Tg^{-1/2}F^{(q)}g^{-1/2}U.
 \label{eq:molecularinternalmodes}
\end{equation}
The gradient term in Eq.~\eqref{eq:moleculargradientcurvature} changes the
harmonic surface away from stationary points. It cannot be omitted and
then recovered by rotating a Cartesian normal-mode basis. This is the
coordinate dependence discussed by Natanson and co-workers and by
Jackels, Gu, and Truhlar.\cite{Natanson1991,Jackels1995}
The treatment of a collinear reacting group also relates directly to the
regular bending coordinates of Chuang and Truhlar.\cite{Chuang1997}

Table~\ref{tab:internalpath} and Figure~\ref{fig:internalpath} compare both
harmonic definitions on the same adaptive IRC. The original fixed-step
path produced artificial uphill steps and mixed numerical path errors
with the transverse-coordinate problem. Adaptive integration removes the
uphill steps, but Cartesian transverse modes remain imaginary at 30 of
the 34 sampled geometries. The internal valence surface gives 11 positive
transverse frequencies at every sampled geometry. No negative frequency
is discarded, clipped, or replaced by its absolute value.

\begin{table}[htbp]
\caption{Molecular transverse-mode checks on the CBE2009 H + CH$_4$ PES.
The frequency and convergence entries use the refined path. These checks
do not measure the error of a molecular rate constant.}
\label{tab:internalpath}
\begin{tabular}{lr}
\toprule
Quantity & Result\\
\midrule
Sampled geometries & 34\\
Geometries with imaginary Cartesian modes & 30\\
Geometries with imaginary internal modes & 0\\
Lowest internal frequency / cm$^{-1}$ & @MIN@\\
Largest change on IRC refinement / cm$^{-1}$ & @IRC@\\
Largest change on derivative-step halving / cm$^{-1}$ & @FD@\\
Largest geometry change on IRC refinement / \AA & $@GEOM@$\\
Cartesian/internal difference at the saddle / cm$^{-1}$ & $@TS@$\\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[htbp]
\centering
\begin{tikzpicture}[x=0.83cm,y=0.0036cm]
 \draw[->] (-4.3,-270)--(4.5,-270);
 \draw[->] (-4.3,-270)--(-4.3,640);
 \draw[gray,dotted] (-4.2,0)--(4.2,0);
 \foreach \x in {-4,-2,0,2,4}
  {\draw (\x,-270)--(\x,-288);\node[below,font=\scriptsize] at (\x,-288){\x};}
 \foreach \y in {-200,0,200,400,600}
  {\draw (-4.3,\y)--(-4.4,\y);\node[left,font=\scriptsize] at (-4.4,\y){\y};}
 \draw[blue,thick] plot coordinates {@INTERNAL@};
 \draw[red,dashed,thick] plot coordinates {@CARTESIAN@};
 \node[rotate=90,font=\scriptsize] at (-5.25,180){Lowest signed frequency / cm$^{-1}$};
 \node[below,font=\scriptsize] at (0,-395){Signed IRC arc / \AA\,amu$^{1/2}$};
 \draw[blue,thick] (-3.7,570)--(-3.1,570);
 \node[right,font=\scriptsize] at (-3.05,570){Internal};
 \draw[red,dashed,thick] (1.0,570)--(1.6,570);
 \node[right,font=\scriptsize] at (1.65,570){Cartesian};
\end{tikzpicture}
\caption{Lowest transverse frequency on the same adaptively integrated
CBE2009 molecular path. Imaginary frequencies are represented by negative
signed values. Positive arc points toward \ce{CH4 + H}. Curves join the
34 sampled geometries of the base adaptive path and are not additional
spectral evaluations; Table~\ref{tab:internalpath} reports refinement checks.}
\label{fig:internalpath}
\end{figure}

The refinement halves the maximum integration step from 0.01 to 0.005
\AA\,amu$^{1/2}$ and tightens the relative and absolute integration
tolerances from $(2\times10^{-9},2\times10^{-10})$ to
$(5\times10^{-10},5\times10^{-11})$. Separately, internal-coordinate
finite-difference steps of $2\times10^{-4}$ and $10^{-4}$ are compared
(in \AA\ for stretches and radians for angles). The positivity of the
internal spectrum survives both checks. Unit tests additionally confirm
that true negative curvatures remain negative, that rigid transformations
leave spectra unchanged, and that the forming and breaking stretches
are independent.

These results support using internal valence surfaces preferentially in
this molecular SCT calculation, consistently with the earlier
reaction-path literature. They establish neither general superiority for
every internal chart nor quantitative agreement of completed SCT or
SCTST rate constants with quantum dynamics. In particular, fragment
asymptotes, the saddle-displacement limit, tunneling actions, and thermal
rates require their own convergence and physical validation.
'''
    replacements={
        '@MIN@':f"{checks['minimum_internal_frequency_cm']:.3f}",
        '@IRC@':f"{checks['max_IRC_refinement_frequency_cm']:.3f}",
        '@FD@':f"{checks['max_derivative_step_frequency_cm']:.3f}",
        '@GEOM@':f"{checks['max_geometry_refinement_A']/1e-7:.2f}\\times10^{{-7}}",
        '@TS@':f"{checks['stationary_cartesian_internal_max_frequency_difference_cm']/1e-4:.2f}\\times10^{{-4}}",
        '@INTERNAL@':coords('transverse_frequencies_cm'),
        '@CARTESIAN@':coords('cartesian_transverse_frequencies_cm')}
    for key,value in replacements.items():block=block.replace(key,value)
    source=PAPER.read_text()
    text=START+'\n'+block+'\n'+END
    if START in source:
        a=source.index(START);b=source.index(END)+len(END);source=source[:a]+text+source[b:]
    else:source=source.replace('\\section{Discussion and development priorities}',text+'\n\n\\section{Discussion and development priorities}')
    PAPER.write_text(source)

if __name__=='__main__':run()
