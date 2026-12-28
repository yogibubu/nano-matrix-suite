# Reuse of active thermal traces and a coupled-coordinate ensemble

Both molecular checks ran on Oracle using saved electronic inputs. The active
trace preparation shares the phase factors across the states on a fixed energy
and time grid. Subsequent calls contract the five trace forms with an arbitrary
batch of populations. The caller sets the active-state domain and checks
its adequacy at the largest temperature. In a product model the analytic
harmonic bath is evaluated independently at each temperature.

## Naphthalene VCI

`check_naphthalene.py` uses the existing ground-electronic-state shell-2 VCI
archive `pdvci-development-20261020/experiments/20261020_refinement` on Oracle.
The archive provides 12 roots in a 9077-function product basis and the three
dipole matrices. The check uses the sum of squared dipole amplitudes and
identical 1 cm^-1 bins in the state-resolved and independent traces.
The finite-model comparison at 0, 297, 423, 573 and 773 K is accurate to
5.2e-19 in absolute trace units. Median one-thread times for the active
contraction alone were 15.1 ms for bank preparation, 0.70 ms for all five
reweightings and 22.95 ms for five independent contractions. The last
retained level still carries 5.7% of the normalized finite-model population
at 773 K, so the test checks numerical reuse rather than thermal completeness.
The [published archive](https://doi.org/10.5281/zenodo.17779461) contains
UV profiles and a semiclassical example, without the corresponding two-surface
naphthalene force fields. This control uses the S0 infrared dipoles.

## p-Terphenyl at 298.15 K

`check_pterphenyl.py` reads the four archived inputs from the manuscript
evidence: `torsion-frozen-44.json`, `torsion-fit-40/fit-report.json`,
`torsion-refinements-44/native-fields.npz`, and the approved
`torsion-validation-refresh-proposal/proposal.json`. Copy these four files
into one input directory. The numerical run uses a 75-degree half-width and
41/51 sine functions per rotor. The full-metric model uses the approved S0
coupled Fourier surface. The independent and harmonic models use diagonal
frozen inertia at the same reference minimum. A fourth control keeps the
coupled potential with the frozen diagonal inertia.

The thermal quadrature gives a joint probability over both torsions. A
200,000-member sample reproduces the corresponding quadrature profile within
0.36% in half-L1 for the coupled 51-function model. All profiles use the same
frozen gap surface and unit strength, with 5 cm^-1 bins and 100 cm^-1 Gaussian
standard deviation. The 51-function coupled result differs by 28.0% from
harmonic sampling and by 0.38% from the independent anharmonic control.
The change on increasing the basis from 41 to 51 functions is 0.85%, and the
change from 480 to 640 thermal states is 0.73%. These controls resolve the
overall anharmonic effect. The small coupled-minus-independent difference is
below the tested numerical changes. The S1 gap surface was qualified in
the earlier emission domain. These vertical-gap distributions diagnose
sensitivity to the choice of ensemble on this fixed surface.
