# Glycine: frequencies from fitted ZAFF versus QM Hessian differences

Same saved Cartesian normal-mode geometries, Hessian-only central finite differences, h=0.16 dimensionless.
Frequencies in cm⁻¹. The fit was frozen before this comparison. Mode 1 uses separate DVR; all other modes use the same TRINITY SAM treatment.

| Mode | QM harmonic | ZAFF harmonic | QM anharmonic | ZAFF anharmonic | ZAFF − QM |
|---:|---:|---:|---:|---:|---:|
| 1 | 64.10 | 64.55 | DVR | DVR | DVR |
| 2 | 236.39 | 236.36 | 207.72 | 208.91 | 1.19 |
| 3 | 261.86 | 261.90 | 261.57 | 263.85 | 2.28 |
| 4 | 464.18 | 464.19 | 459.03 | 458.57 | -0.45 |
| 5 | 511.21 | 511.20 | 499.60 | 498.56 | -1.04 |
| 6 | 637.58 | 637.57 | 630.57 | 628.67 | -1.90 |
| 7 | 677.05 | 677.08 | 644.24 | 643.33 | -0.91 |
| 8 | 836.02 | 836.04 | 815.49 | 813.54 | -1.95 |
| 9 | 931.21 | 931.21 | 919.38 | 918.95 | -0.43 |
| 10 | 965.18 | 965.19 | 911.94 | 911.63 | -0.30 |
| 11 | 1147.39 | 1147.38 | 1114.33 | 1115.38 | 1.05 |
| 12 | 1183.22 | 1183.22 | 1146.83 | 1147.44 | 0.61 |
| 13 | 1195.92 | 1195.91 | 1169.08 | 1167.21 | -1.87 |
| 14 | 1330.32 | 1330.31 | 1315.81 | 1315.67 | -0.14 |
| 15 | 1405.42 | 1405.44 | 1367.79 | 1369.11 | 1.32 |
| 16 | 1421.41 | 1421.41 | 1396.62 | 1397.14 | 0.52 |
| 17 | 1486.05 | 1486.05 | 1449.91 | 1449.50 | -0.41 |
| 18 | 1715.82 | 1715.81 | 1650.98 | 1651.23 | 0.25 |
| 19 | 1849.54 | 1849.54 | 1818.18 | 1818.75 | 0.57 |
| 20 | 3061.78 | 3061.79 | 2953.59 | 2952.61 | -0.98 |
| 21 | 3098.67 | 3098.67 | 2943.63 | 2944.48 | 0.85 |
| 22 | 3473.77 | 3473.77 | 3251.26 | 3251.08 | -0.18 |
| 23 | 3550.24 | 3550.23 | 3366.90 | 3367.58 | 0.67 |
| 24 | 3680.32 | 3680.33 | 3491.82 | 3491.68 | -0.14 |

MAE 0.871; RMS 1.067; maximum 2.284 (mode 3).

This is a comparison of two PES representations, not a claim that the quartic QM finite-difference representation is uniformly more accurate.
The additional common-harmonic control is saved in dynamics_frequency_comparison.json.
