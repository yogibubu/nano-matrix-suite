# Independent pyrazine TDA-B3LYP/6-31G* reference: completed

GDV revision J.32+ on Mac Studio supplies analytic TDA gradients and Hessians.
The final optimized geometry has 24 positive frequencies; maximum Cartesian
gradient is 2.22e-7 Ha/bohr. The D2h b1g nu10a displacement tracks into mode 3
at 376.286944 cm^-1 with mass-weighted Cartesian overlap .999992955 after a
proper rigid alignment. The final structure is planar within 2.91e-6 Angstrom.
The original D2h stationary point has nu10a=534.717125 cm^-1 and one unstable
in-plane b3g mode at -830.281439 cm^-1; it is a saddle, not a stable minimum.

## Authoritative result files

- gdv_final_results.json, pyrazine_s1_refined.fchk,
  pyrazine_gdv_s1_refine.log: final stable minimum and analytic Hessian.
- gdv_d2h_results.json, pyrazine_s1_d2h.fchk,
  pyrazine_gdv_s1_d2h.log: symmetry-preserving saddle.
- pyrazine_s0.fchk: ground reference with 24 positive frequencies.
- analyze_gdv.py: existing MATRIX FCHK parser and mode-convention conversion,
  mass-weighted rigid alignment and mode overlaps.
- pyrazine_gdv_*.gjf: exact archived GDV inputs, including restarts.

The calculation used B3LYP/6-31G(d), the Gaussian 6D convention, UltraFine
integration, eight shared processes and 8 GB memory. The final run uses
TDA=(NStates=6,Root=1,Conver=9), SCF=(Conver=11,XQC),
Opt=(VeryTight,CalcFC,MaxCycles=100,MaxStep=5), NoSymm and
Freq=(Analytic,HPModes). These record the calculations actually executed;
no recalculation, fitting or production-default change is made for publication.

## Archived history and reproduction

The original automatic-coordinate/symmetry-following optimization lost D2h
and ended with a SABF symmetry error. A five-variable D2h Z-matrix stationary
search and full analytic Hessian established the unstable mode. A 0.15-bohr
Cartesian displacement along it initiated an unconstrained branch. Its first
40-step run reached small forces but hit the step limit; a Cartesian refinement
then stalled at the displacement criterion and was interrupted. The final
redundant-internal-coordinate refinement with tighter TDA convergence passed
all convergence criteria and terminated normally, including the full analytic
frequency calculation. Logs preserve the different outcomes; no failed job
is counted as a completed minimum. The in-plane symmetry breaking, rather
than a planarity change, is the relevant geometry distinction.

The standalone GDV comparison is not a LINK optimization qualification.
No posterior spectral offset or frequency scaling is applied. No GDV program
source, executable or binary checkpoint is redistributed. Existing PySCF setup
files are historical: that numerical-Hessian route was terminated before any
excited-state Hessian was produced. native_input.npz and pyscf_S0_start.xyz
supplied starting/preconditioning data only; GDV independently optimized both
states. Exact files and hashes are retained for the numerical record.

The fixed-geometry native control is archived separately in
../pyrazine_native_at_b3lyp_20261022/ and is a numerical directional curvature,
not a full native analytic Hessian at the DFT geometry.
