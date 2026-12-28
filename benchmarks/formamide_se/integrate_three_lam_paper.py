"""Integrate completed monomer results into the FAM/Ia/Ib/Ic manuscript."""
from pathlib import Path
import os,re,shutil

PAPER=Path(os.environ.get('FAM_PAPER_ROOT',Path(__file__).resolve().parent))
ARTIFACTS=Path(os.environ.get('FAM_PAPER_ARTIFACTS',PAPER/'tmp/FAM_3LAM_artifacts'))


def marked(text,name,content,before):
    pattern=r'% '+name+r'_BEGIN.*?% '+name+r'_END\n?'
    text=re.sub(pattern,'',text,flags=re.S)
    return text.replace(before,'% '+name+'_BEGIN\n'+content+'\n% '+name+'_END\n\n'+before,1)


def main():
    if ARTIFACTS.exists():
        for folder in ('figures','tables'):
            for source in (ARTIFACTS/folder).glob('*'):shutil.copy2(source,PAPER/folder/source.name)
        shutil.copytree(ARTIFACTS/'data',PAPER/'data/FAM_3LAM',dirs_exist_ok=True)
    template=Path(__file__).with_name('paper_FAM_3LAM_section.tex')
    if template.exists():shutil.copy2(template,PAPER/'FAM_3LAM_section.tex')
    if not (PAPER/'FAM_3LAM_section.tex').exists():raise FileNotFoundError('Monomer section source missing')
    path=PAPER/'formamide_water_SE.tex';text=path.read_text()
    start=text.index('\\title{');position=start+len('\\title{');depth=1
    while depth:
        if text[position]=='{':depth+=1
        elif text[position]=='}':depth-=1
        position+=1
    title=r'\title{Formamide and its monohydrates:\\semiexperimental equilibrium structures\\and coupled large-amplitude dynamics}'
    text=text[:start]+title+text[position:]
    text=text.replace('pdftitle={Semiexperimental structure of cyclic formamide-water}','pdftitle={Formamide and its monohydrates: equilibrium structures and large-amplitude dynamics}')
    abstract=r'''\begin{abstract}
Formamide and its experimentally observed monohydrate motifs Ia, Ib and Ic are considered within a common structural and nuclear-motion framework. Quantitative equilibrium-structure results are presented for isolated formamide and cyclic Ia. For Ia, a single parent electronic field and path generate isotope-resolved VPT2--DVR corrections without new isotope electronic calculations. Seven of eight measured species enter the structural fits; the free-water-H deuterated species remains discordant after its own DVR correction. PCS4 and NERD planar refinements stay within 2~m\AA{} and $0.3^\circ$ of their reference predicates, with $AC$ RMS residuals of 0.9416 and 0.7403~MHz. For isolated formamide, three coupled odd coordinates describe independent amide- and formyl-H out-of-plane motion. An analytic surface from 95 existing electronic geometries, transverse mean response and isotope-specific zero-point energies supply matched three-LAM DVR corrections while retaining the complete declared isotope-transformed field. A rigorously planar, nine-coordinate ESALC-I fit with NERD predicates of 3~m\AA{} and $0.5^\circ$ and a parent objective multiplier of 1000 gives 5.351~kHz RMS for the 20 new parent lines and 0.753251~MHz for all 60 fitted lines. Numerical tensor changes reach 12.199~kHz; physical structural uncertainties are not inferred from conditional curvature. Potentials, coupled levels, full geometries and fit controls are reported. The Ib/Ic structures and experimental component constraints are retained, and the infrared extension is defined using archived dipole derivatives; complete comparative IR spectra are reserved for that subsequent analysis.
\end{abstract}'''
    text=re.sub(r'\\begin\{abstract\}.*?\\end\{abstract\}',lambda _:abstract,text,flags=re.S)
    text=text.replace('The treatment remains one dimensional for the selected large-amplitude motion, with mixed large-/small-amplitude contributions only approximately represented.',r'The cyclic-Ia treatment remains one dimensional for the selected large-amplitude motion, with mixed large-/small-amplitude contributions only approximately represented. Section~\ref{sec:fam3} develops the separate three-mode treatment of isolated formamide. The intended scope also includes Ib and Ic and a subsequent infrared comparison.')
    old=r'\section{Additional formamide--water binding motifs}'
    new=r'\section{Formamide--water isomers Ib and Ic}'
    text=text.replace(old,new)
    if r'\input{FAM_3LAM_section.tex}' not in text:text=text.replace(new,r'\clearpage'+'\n'+r'\input{FAM_3LAM_section.tex}'+'\n'+r'\clearpage'+'\n\n'+new,1)
    infrared=r'''\subsection{Experimental component constraints and structural scope}
Ib and Ic belong to the present study alongside Ia; they are not replaced by the isolated-monomer calculation. Their spectral interpretation must retain the constraints of the microwave analysis.\cite{blanco} For Ib the two fitted components share the spectroscopic parameters except for $B$ and $C$. For Ic the component spectra constrain $B+C$ most directly; $B$ and $C$ are strongly correlated, while $A$ and the adopted quadrupole parameters require the restrictions discussed in the experimental analysis. Component-specific residuals therefore cannot be interpreted as independent, equally determined structural data. The structures in Figure~\ref{fig:IbIc} are NERD references, not completed SE determinations for these motifs.

\section{Infrared extension and dipole derivatives}
The infrared part of the study will cover isolated formamide and the Ia, Ib and Ic monohydrates. The recent formamide--water study of Krupa et al.\cite{krupa} provides the comparison for the completed anharmonic spectra. The present extension is designed to retain the declared isotope-transformed field and replace selected large-amplitude contributions at the observable level, with an explicitly matched subtraction to prevent double counting.

For formamide, electronic dipoles and their native-coordinate Jacobians are retained at the same 95 source geometries. The active-coordinate dipole model includes the linear transverse response, and the isotope DVR archive contains transition moments and strengths for the three-coordinate subspace. Both the nuclear eigenstates and the body-frame transport depend on the isotopic masses. These data preserve the property information needed for intensities, rather than providing energies alone. The first three-mode levels shown here are not the full IR spectrum: nine transverse modes, resonance handling and the consistent intensity replacement still belong to the subsequent spectral assembly. Corresponding water-torsion and property treatments must be established separately for Ib and Ic. No complete IR line list or quantitative superiority over the published IR spectra is claimed at this stage.
'''
    text=marked(text,'FAM_IR_SCOPE',infrared,r'\section{Conclusions}')
    conclusion=r'''For isolated formamide, a coupled three-mode calculation permits a planar equilibrium fit without absorbing the missing dynamics into static pyramidalization. The archived planar 2D and new 3D strict-predicate fits have overall RMS residuals of 4.8984 and 0.7830~MHz, respectively. With broader NERD predicates and parent priority 1000, the adopted planar result reaches 5.351~kHz on the 20 new parent lines; the 60-line RMS remains 0.753251~MHz, chiefly limited by isotope residuals. All physical distances and angles stay within 3~m\AA{} and $0.5^\circ$ of NERD. The maximum observed numerical tensor change of 12.199~kHz slightly exceeds the original 10~kHz target and is reported independently of the parent line RMS. The local quadratic bath and fixed-origin mixed-rotation treatment remain explicit approximations. Ib and Ic, and the full IR spectra of the monomer and three monohydrates, define the subsequent spectroscopic stage.'''
    text=marked(text,'FAM_3LAM_CONCLUSION',conclusion,r'\section*{Data and reproducibility}')
    reproducibility=r'''The isolated-formamide addition supplies the 95-point source, analytic BO and bath models, isotope ZPE models, all five hybrid corrections, six planar fit controls, full NERD--SE geometry comparison and the numerical-gate record in \texttt{data/FAM\_3LAM}. Coupled levels, raw and displayed marginal arrays and vector figure files accompany the manuscript. The adopted weight-1000 result and the original experimental line subset are included; the complete 83-line parent fit is not reconstructed from the 20-line SI subset. The 95-point electronic acquisition is separately accounted for and is not included in the independent two-Hessian-equivalent parent-field cost statement. No new QM or DVR calculation was launched to prepare the manuscript figures. The complete numerical campaigns remain in the adjacent \texttt{IR\_FAM\_20261024} directory.'''
    text=marked(text,'FAM_3LAM_DATA',reproducibility,r'\clearpage'+'\n'+r'\appendix')
    text=text.replace(r'\section{Projected targets for all fitted species}',r'\section{Planar-projected targets for cyclic Ia}').replace(r'\section{Reference-specific reproducibility requirements}',r'\section{Reference-specific reproducibility for cyclic Ia}')
    path.write_text(text)
    (PAPER/'README.txt').write_text('MANUSCRIPT UPDATE - 25 October 2026\n\nScope: FAM and monohydrates Ia, Ib, Ic; full IR spectra are the subsequent stage.\nQuantitative new addition: planar FAM 3-LAM fit, NERD predicates 0.003 A / 0.5 deg, parent priority 1000.\nFinal PDF: output/pdf/formamide_water_SE.pdf\nTeX uses FAM_3LAM_section.tex, bundled tables and vector figures; keep these files together.\nData and figure arrays: data/FAM_3LAM. No new electronic or DVR calculation was required for the manuscript update.\nNumerical tensor changes reach 12.199 kHz; not all species pass the original 10 kHz target. Physical SE error bars are not assigned.\n\nCompile: pdflatex -interaction=nonstopmode -halt-on-error -output-directory=output/pdf formamide_water_SE.tex (twice).\nThe source and PDF before this update are preserved under archives/before_FAM_3LAM_20261025.\nThe legacy Ia table builder requires the adjacent campaign directories. build_paper_data.py subsequently restores the new monomer section through integrate_three_lam_paper.py.\n')
    print('Integrated FAM/Ia/Ib/Ic manuscript:',path)


if __name__=='__main__':main()
