# Ia directly measured relaxed field: 26 October 2026

## Electronic acquisition and backups

All 16 constrained revDSD/jun-cc-pVTZ Opt/Freq sources completed normally:
14 training points and two mixed held-out points. Every completed input,
output, checkpoint, formatted checkpoint and property payload was copied
to the laptop and verified against its acquired SHA256. The electronic
campaign terminated with zero failed points. No isotopologue QM or dense
QM grid was used.

Complete Cartesian gradients/Hessians were transported with the internal
coordinate curvature term. All transverse internal Hessians are positive.
The remaining transverse optimization gradients imply local quadratic
energy corrections no larger than 0.0384 cm^-1 in magnitude. These are
explicit reductions of the acquired jets, not silently replaced QM sources.
The raw geometries and fields remain archived.

## Analytic representation

The scalar is a periodic reference-anchored expansion with a Hermite
correction from the measured minimum energies, gradients and Schur Hessians.
Zero residual jets at the reference and the interpolation power preserve
the complete reference quartic anchor. The mean transverse response uses
the measured positions and implicit first derivatives. Missing second
response jets are explicitly labelled local regression estimates from
the measured values/first derivatives; they are not QM observations.
Native reference second response jets remain exact.

The positive matrix-log bath retains the measured transverse Hessians.
Only independently measured axis/water interactions are fitted globally;
reference higher jets are retained locally. Reflection is simultaneous
inversion of all odd angles. No independent NH or HC reflection symmetry
is assumed. Missing old-path derivatives are masked, not inserted as
zero-valued electronic observations.

The two mixed points are excluded from every training array. After model
development their energy residuals are approximately -0.551 and -4.103
cm^-1; maximum per-atom aligned geometry differences are 0.01315 and
0.02292 angstrom. Relative transverse-Hessian errors are 0.47 and 0.79
percent. These are residual model errors, not a claim of exact electronic
interpolation away from the measured points or a final SE uncertainty.

The broad check over intrinsic angles up to 45 degrees and the complete
water period finds its lowest sampled energy at (0,0,0,45) degrees,
-46.162 cm^-1. This finite check is not a proof about every point in the
four-dimensional domain. Along the independently archived one-LAM path,
relative transverse ZPE discrepancies stay within about 0.023 cm^-1.

Analytic energy gradients and Hessians were checked against finite
differences on Mac Studio (maximum errors about 5.5e-8 and 2.4e-6 cm^-1
in the declared coordinate derivatives). Directional reference-quartic
checks show the expected quadratic finite-step error. The reference
second-response discrepancy is about 2e-15. The archived finite-difference
Hbb-second tensor itself has a bath-index antisymmetry of about 2.02
cm^-1; its symmetric matrix-log reconstruction differs by at most 1.60
cm^-1 against elements as large as about 5e5 cm^-1. No Hessian eigenvalue
clipping is used.

## Nuclear pilot and outstanding work

The independent Oracle campaign is
`/home/enzo/morpheus_fam/Ia_relaxed_DVR_20261026`.
The frozen parent pilot uses P4/q11/k7/w41, 525 angular functions, Q12
for the two remaining odd oscillators, and 54,571 analytic quadrature
nodes. Its six odd harmonic frequencies agree with the full field to
2.7e-11 cm^-1. The 47,775-state nuclear solve completed with levels
1235.198773, 1242.603072 and 1397.887291 cm^-1; the first two eigenvector
residuals are about 8e-12 cm^-1. These levels are pilot results, not a
basis-convergence claim.

A missing vectorized-observable runtime module initially stopped the
postprocessing. The missing dependencies were copied into the private
campaign runtime. Completed geometry caches and nuclear eigenstates were
preserved, and the pipeline resumed at local rotational contractions.
General pipeline recovery now skips a completed nuclear checkpoint.

The completed parent pilot gives hybrid DeltaVib
(-87.803256, -209.009835, -100.967872) MHz. Its paired-response relative
residual is about 9.8e-11. A P6/1260-angular-function calculation at the
same quadrature is running as an intrinsic-basis control; it replays the
completed physical fields. The seven other mass-specific P4 nuclear
calculations are queued in a two-worker batch, sharing the completed
geometry cache while retaining separate masses and observable caches.
They do not launch any QM.

The numerical/model sensitivity, isotope production and final PCS4/NERD
SE comparison remain distinct stages. A separate I/O process copies
completed nuclear checkpoints and observable fields to the laptop.
Nothing in this review replaces the previously adopted SE fit. The planar
equilibrium reference, agreed geometric predicates and parent priority
remain unchanged.
