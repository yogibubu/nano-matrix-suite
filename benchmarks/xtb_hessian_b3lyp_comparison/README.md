# B3LYP/6-31+G* harmonic comparisons

This campaign adds analytic B3LYP/6-31+G* Hessians for the same frozen
whole-molecule split used in the MP2/def2-TZVP study: 13 training molecules,
seven validation molecules, and saccharin as external validation.
Experimental fundamentals are never targets.

All 21 geometries were optimized and all analytic Cartesian Hessians were
computed through KeyMaker on MAC-STUDIO with native GDV
`B3LYP/6-31+G* Opt Freq`, GDV-detected symmetry, two threads and 8 GB per job.
`NoSymm` and forced point groups were not used. Four jobs ran concurrently.
Every calculation terminated normally. Twenty cases are true minima; the
shallow saccharin mode (-19.01 cm-1) is retained and excluded by the same
explicit low-mode policy used for MP2.

Two distinct comparisons are made. First, B3LYP/6-31+G* is treated as the
lower level and MP2/def2-TZVP as the harmonic reference. The Cartesian
Hessians are transformed onto the same ORACLE-perceived, SMITH-constructed
R/A/L/SOOP/D primitive pool. Five family factors are fitted, and every
off-diagonal element is scaled by the geometric mean of its two diagonal
factors. No tested hydrogen-role split lowers the validation RMS, so the
plateau remains at five factors.

Second, LINK-XTB is fitted independently to B3LYP/6-31+G* and MP2/def2-TZVP
with the same atom-type-free Mayer/SCC model and validation protocol.

| Lower level -> reference | Validation RMS, raw | Validation RMS, scaled | Validation overlap, raw | Validation overlap, scaled | Saccharin RMS, raw | Saccharin RMS, scaled |
|---|---:|---:|---:|---:|---:|---:|
| B3LYP/6-31+G* -> MP2/def2-TZVP | 19.83 cm-1 | 16.42 cm-1 | 0.969 | 0.973 | 26.82 cm-1 | 27.30 cm-1 |
| LINK-XTB -> MP2/def2-TZVP | 70.40 cm-1 | 32.23 cm-1 | 0.924 | 0.930 | 62.59 cm-1 | 33.53 cm-1 |
| LINK-XTB -> B3LYP/6-31+G* | 62.74 cm-1 | 34.10 cm-1 | 0.928 | 0.936 | 54.82 cm-1 | 28.62 cm-1 |

The B3LYP-to-MP2 correction is small and does not improve the external
saccharin frequency RMS; in practice, B3LYP/6-31+G* needs no empirical
scaling for this use. The result is nevertheless methodologically different
from multiplying frequencies: scalar frequency scaling leaves normal-mode
eigenvectors unchanged, whereas primitive-Hessian congruence changes the
force field and therefore can improve both frequencies and mode shapes.

The LINK-XTB correction is substantial toward either high-level target. Its
similar final validation RMS for B3LYP and MP2 is consistent with their small
mutual Hessian difference: LINK-XTB can be mapped a priori onto either
high-level curvature model. This conclusion concerns Hessians, frequencies,
and mode shapes rather than absolute electronic energies.

Files:

- `campaign.v1.json`: immutable split and B3LYP record routing;
- `records/*.json`: aligned analytic B3LYP Hessians and provenance;
- `fit/b3lyp_to_mp2_fit.v1.json`: five-factor B3LYP-to-MP2 result;
- `fit/xtb_to_b3lyp_fit.v1.json`: LINK-XTB-to-B3LYP result;
- `import-summary.json`: minimum and termination audit.
