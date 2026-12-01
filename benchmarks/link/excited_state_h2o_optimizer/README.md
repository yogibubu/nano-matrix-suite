# H2O excited-state LINK optimizer benchmark

This directory is deliberately separate from the excited-state selective
force-field manuscript.  It is working material for a future MATRIX/LINK
optimizer study.

## Frozen protocol

- molecule/state: H2O S2;
- basis: cc-pVDZ;
- initial geometry: R(OH) = 1.049537903 A, angle(HOH) = 115.066827 degrees;
- symmetry-preserving LINK space: the two totally symmetric C2v SONICs;
- hardware: `mac-studio`, four total OpenMP workers;
- eT version: v2.5.1, commit `9eeed6852ecb955cad85c46db788c71960c2f53e`.

## Verified eT results

| electronic model | derivatives | optimizer | steps | electronic evaluations | wall time (s) | R(OH) (A) | angle (deg) |
|---|---|---:|---:|---:|---:|---:|---:|
| EOM-CC2 | central energy differences | eT native | 7 | 14 | 31.74 | 1.240690953 | 89.003521 |
| EOM-CC2 | adaptive SONIC energy differences | LINK | 6 | 25 | 7.20 | 1.240696013 | 89.003226 |
| EOM-CCSD | analytic gradient | eT native | 7 | 7 | 6.02 | 1.281156077 | 88.400045 |
| EOM-CCSD | analytic gradient | LINK | 6 | 7 | 7.10 | 1.281200728 | 88.399657 |

CC2 is the decisive energy-only comparison because eT 2.5.1 does not expose
an analytic excited-state CC2 gradient.  LINK is 4.41 times faster in wall
time by evaluating displacements concurrently in the two physical SONICs.
For analytic CCSD gradients, LINK is within 18% of the native eT time.

## Gaussian status

The native double-hybrid TD optimization in `results/gaussian_working` is a
normal-termination probe, not a completed cross-optimizer benchmark.  During
the LINK trial the Gaussian adapter was found to select the last SCF energy
instead of the excited-state `E(CIS(D))` value.  The parser has been corrected,
but all Gaussian LINK timings obtained before that correction are invalid and
are intentionally absent here.  Gaussian must be rerun before this part can be
reported.
