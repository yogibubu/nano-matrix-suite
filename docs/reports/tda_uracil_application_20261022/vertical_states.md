## State-resolved vertical-energy benchmark

QUEST TBE are correlated electronic vertical energies (CCSDT/small basis plus a CC3 basis correction), not TD-DFT or experimental band maxima. This is the appropriate electronic-energy benchmark. Oscillator strengths are LR-CCSD/AVTZ theoretical estimates.

| Reference | Target / family | QUEST / eV | Original / eV | Selected / eV | std2 / eV | f selected | f LR-CCSD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| b3lyp_avdz | 0 / npi | 4.9350 | 4.6553 | 4.7952 | 4.6535 | 0.0004 | 0.0000 |
| b3lyp_avdz | 1 / ppi | 5.3810 | 5.0556 | 5.1842 | 5.0749 | 0.1999 | 0.1990 |
| b3lyp_avdz | 2 / rydberg | 6.0520 | 6.0257 | 6.1607 | 6.1006 | 0.0109 | 0.0030 |
| b3lyp_avdz | 3 / ppi | 6.2870 | 5.8171 | 5.9288 | 5.7738 | 0.0280 | 0.0470 |
| b3lyp_avdz | 4 / npi | 6.3120 | 5.7514 | 5.8691 | 5.6905 | 0.0001 | 0.0000 |
| b3lyp_avdz | 5 / ppi | 6.7360 | unresolved | unresolved | unresolved | unresolved | 0.1980 |
| pbe0_avdz | 0 / npi | 4.9350 | 4.8020 | 4.9809 | 4.7150 | 0.0004 | 0.0000 |
| pbe0_avdz | 1 / ppi | 5.3810 | 5.1630 | 5.3259 | 5.0975 | 0.2213 | 0.1990 |
| pbe0_avdz | 2 / rydberg | 6.0520 | 6.1374 | 6.3075 | 6.1349 | 0.0107 | 0.0030 |
| pbe0_avdz | 3 / ppi | 6.2870 | 6.0091 | 6.1511 | 5.8677 | 0.0354 | 0.0470 |
| pbe0_avdz | 4 / npi | 6.3120 | 5.9682 | 6.1233 | 5.8170 | 0.0000 | 0.0000 |
| pbe0_avdz | 5 / ppi | 6.7360 | unresolved | unresolved | unresolved | unresolved | 0.1980 |
| pbe0_avtz | 0 / npi | 4.9350 | 4.8157 | 4.9936 | 4.7218 | 0.0004 | 0.0000 |
| pbe0_avtz | 1 / ppi | 5.3810 | 5.2477 | 5.4073 | 5.0945 | 0.2083 | 0.1990 |
| pbe0_avtz | 2 / rydberg | 6.0520 | 6.1048 | 6.2760 | 6.1032 | 0.0096 | 0.0030 |
| pbe0_avtz | 3 / ppi | 6.2870 | 6.0526 | 6.1927 | 5.8639 | 0.0344 | 0.0470 |
| pbe0_avtz | 4 / npi | 6.3120 | 5.9759 | 6.1295 | 5.8133 | 0.0000 | 0.0000 |
| pbe0_avtz | 5 / ppi | 6.7360 | unresolved | unresolved | unresolved | unresolved | 0.1980 |

Five of six targets are assigned; the third compact pi-to-pi* target remains unresolved. The Rydberg regression is retained. At PBE0/AVTZ the first n-to-pi* and pi-to-pi* errors are +0.0586 and +0.0263 eV; this does not establish the accuracy of an entire experimental vibronic spectrum.

Independent corroboration: Epifanovsky et al., J. Phys. Chem. A 112, 9983-9992 (2008), https://doi.org/10.1021/jp803758q, estimate approximately 5.0 +/- 0.1 and 5.3 +/- 0.1 eV with EOM coupled cluster including triples and MRCI. Their ground-state geometry differs, so these numbers are not pooled into the fixed-geometry QUEST errors.

Electronic vertical errors and display-broadened band-maximum displacements answer different questions. Neither a small nor a large displacement from the measured band maximum alone establishes the validity of lambda=0.9. The electronic benchmark and experimental observable should be reported separately.
