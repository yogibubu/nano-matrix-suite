# Saccharin ZAFF benchmark

This benchmark promotes the existing ORACLE/SMITH/ARCHITECT saccharin run into
the tracked LCB26 validation path.  The source is the L1 SONIC frequency job on
`researcher@oracle.example.invalid`; the equilibrium PL2 geometry remains the independent LCB26
geometry reference.

The enriched `xyzin` contains the Cartesian Hessian, APOC CM5 charges, APOC
Mayer bond orders, ORACLE PICs and the frozen local SONIC definition required
to rebuild the ZAFF field without parsing a private QM format.

The benchmark is PIC/Hessian based.  Its purpose is to audit atom classes and
the S=O, S--N and C--S parameter block, then compare the transferable ZAFF
model with the molecule-specific harmonic ceiling.  Periodicity and barrier
seeds come from the current SMITH contract and remain marked for scan/Hessian
validation.

`saccharin.zaff.json` is the current CHARM-based ARCHITECT rebuild. It contains
17 atoms, five native CHARM puckering coordinates for the fused five- and
six-membered rings, and four ZAFF levels with 202, 262, 262 and 1035
parameters. The planar reference makes the phases gauge-fixed at zero; the
output says so explicitly rather than printing an undefined or numerically
meaningless tiny angle. No fitted ring surface is claimed from these reference
data alone.

`current_validation.json` passes with maximum gradient and Hessian errors of
4.75e-15 hartree/bohr and 1.74e-12 hartree/bohr2, respectively.
`lcb25_similarity.json` compares 331 usable LCB25 PCS2 entries: 2-pyridinone is
the best whole-molecule donor (combined score 0.3162), which quantitatively
exposes the sulfur/nitrogen coverage gap motivating promotion to LCB26.
