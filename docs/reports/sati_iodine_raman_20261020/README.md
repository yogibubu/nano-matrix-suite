# Published-constant iodine harmonic Raman benchmark

System: 127I2, X/B surfaces in a bond-length ESALC coordinate; no fitting,
new electronic-structure calculation, or molecule-specific solver terms.

`run.py` reconstructs native F/G from the Huber-Herzberg/NIST harmonic
constants and reduced mass. The two harmonic minima are 2.6663 and 3.0247 A;
frequencies 214.502 and 125.697 cm^-1; Te=15769.01 cm^-1. A constant effective
unit dipole sets the intensity scale. It is not a predicted SOC transition
moment. Gamma=100 cm^-1 is an illustrative amplitude HWHM, not a measured
state-specific gas-phase lifetime. Only relative excitation-profile shapes
should be interpreted physically in this exercise.

Compare 100 and 140 TI intermediate quanta, an analytic-intermediate TD
propagator with two time steps at the same 2048 fs window, and independently
integrated Gauss-Hermite oscillator overlaps (128 nodes). No new solver branch
is introduced for iodine. The nominal 0 K external progression contains v=1..5.

The independent quadrature differs from native TI by 2.67e-14 of the largest
tensor norm. TD at 0.25 fs differs by 2.01e-6, versus 3.03e-5 at 0.5 fs.
Increasing TI from 100 to 140 quanta changes no reported tensor at the saved
precision. Timings include first-call/cache effects and are not comparative
performance benchmarks.

The reference band positions in summary.json are *derived* from the published
Dunham constants, G(v)-G(0)=omega_e*v-omega_e*x_e*v*(v+1), not digitized
experimental sticks. The harmonic-minus-reference shift grows from 1.2294
cm^-1 at v=1 to 18.441 cm^-1 at v=5. This records harmonic model inadequacy;
no anharmonic correction was inserted in SATI. The reference origin is
15724.57 cm^-1; the harmonic origin is 15724.6075 cm^-1. Its close agreement
reflects cancellation of the two zero-point anharmonicities, not general
harmonic accuracy.

Sources: https://webbook.nist.gov/cgi/cbook.cgi?ID=C7553562&Mask=1000
and Kiefer & Bernstein, J. Mol. Spectrosc. 43, 366 (1972), cited by that
compilation for gas-phase resonance Raman. There is no experimental intensity
or measured excitation-profile reproduction and no executable FCclasses3
comparison. The original numerical anthracene input fields were not retrievable
from the public links checked; published intensity tables were not inverted
to manufacture missing force fields.

Run from the nano-MATRIX source root with its dependencies installed:
`python docs/reports/sati_iodine_raman_20261020/run.py`.
