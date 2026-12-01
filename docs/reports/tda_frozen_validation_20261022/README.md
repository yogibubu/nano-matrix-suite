# Frozen imported-reference validation

Parameters: original Ohno J/K, a_response=0.9*a_ground. No fitting.

Systems: cytosine, thymine, imidazole. Every singlet target in the frozen QUEST records is retained. Per-target correlated TBE methods and LR-CC intensity levels are recorded in each protocol; neither refers to experimental band maxima. Fresh imported-reference validation; no parameter fitting. Prior GFN2-only calibrations do not enter this model. All selected singlet states retained including unresolved targets.

| Basis / molecule | Common / requested | Original MAE / eV | Selected MAE / eV | std2 MAE / eV |
| --- | ---: | ---: | ---: | ---: |
| aug-cc-pVDZ / ALL | 18 / 21 | 0.3843 | 0.2698 | 0.4468 |
| aug-cc-pVDZ / cytosine | 6 / 7 | 0.2510 | 0.1557 | 0.3430 |
| aug-cc-pVDZ / thymine | 7 / 8 | 0.2527 | 0.1647 | 0.3458 |
| aug-cc-pVDZ / imidazole | 5 / 6 | 0.7286 | 0.5541 | 0.7128 |
| aug-cc-pVTZ / ALL | 17 / 21 | 0.3922 | 0.2969 | 0.4811 |
| aug-cc-pVTZ / cytosine | 6 / 7 | 0.2334 | 0.1756 | 0.3474 |
| aug-cc-pVTZ / thymine | 7 / 8 | 0.2452 | 0.1606 | 0.3631 |
| aug-cc-pVTZ / imidazole | 4 / 6 | 0.8877 | 0.7174 | 0.8879 |

## Maximum errors (primary diagnostic)

Maximum errors below apply to the common assigned subset. Missing assignments prevent claiming an error bound for every requested state. No parameter is changed.

| Basis / molecule | Original max / eV | Selected max / eV | std2 max / eV |
| --- | ---: | ---: | ---: |
| aug-cc-pVDZ / ALL | 1.0673 | 0.8939 | 1.0348 |
| aug-cc-pVDZ / cytosine | 0.6305 | 0.4808 | 0.7103 |
| aug-cc-pVDZ / thymine | 0.5471 | 0.4020 | 0.6441 |
| aug-cc-pVDZ / imidazole | 1.0673 | 0.8939 | 1.0348 |
| aug-cc-pVTZ / ALL | 1.1291 | 0.9543 | 1.0939 |
| aug-cc-pVTZ / cytosine | 0.6362 | 0.4846 | 0.7106 |
| aug-cc-pVTZ / thymine | 0.5820 | 0.4354 | 0.6745 |
| aug-cc-pVTZ / imidazole | 1.1291 | 0.9543 | 1.0939 |

### Worst states: aug-cc-pVDZ

- original: imidazole, QUEST target 2 ^1A'' / rydberg, TBE 6.5030 eV, prediction 5.4357 eV, signed error -1.0673 eV.
- original: imidazole, QUEST target 5 ^1A' / rydberg, TBE 7.0390 eV, prediction 6.1370 eV, signed error -0.9020 eV.
- original: imidazole, QUEST target 0 ^1A'' / rydberg, TBE 5.6950 eV, prediction 4.8508 eV, signed error -0.8442 eV.
- selected: imidazole, QUEST target 2 ^1A'' / rydberg, TBE 6.5030 eV, prediction 5.6091 eV, signed error -0.8939 eV.
- selected: imidazole, QUEST target 5 ^1A' / rydberg, TBE 7.0390 eV, prediction 6.2854 eV, signed error -0.7536 eV.
- selected: imidazole, QUEST target 0 ^1A'' / rydberg, TBE 5.6950 eV, prediction 5.0128 eV, signed error -0.6822 eV.
- std2_20: imidazole, QUEST target 2 ^1A'' / rydberg, TBE 6.5030 eV, prediction 5.4682 eV, signed error -1.0348 eV.
- std2_20: imidazole, QUEST target 5 ^1A' / rydberg, TBE 7.0390 eV, prediction 6.0606 eV, signed error -0.9784 eV.
- std2_20: imidazole, QUEST target 0 ^1A'' / rydberg, TBE 5.6950 eV, prediction 4.8474 eV, signed error -0.8476 eV.

### Worst states: aug-cc-pVTZ

- original: imidazole, QUEST target 2 ^1A'' / rydberg, TBE 6.5030 eV, prediction 5.3739 eV, signed error -1.1291 eV.
- original: imidazole, QUEST target 5 ^1A' / rydberg, TBE 7.0390 eV, prediction 6.1045 eV, signed error -0.9345 eV.
- original: imidazole, QUEST target 0 ^1A'' / rydberg, TBE 5.6950 eV, prediction 4.8261 eV, signed error -0.8689 eV.
- selected: imidazole, QUEST target 2 ^1A'' / rydberg, TBE 6.5030 eV, prediction 5.5487 eV, signed error -0.9543 eV.
- selected: imidazole, QUEST target 5 ^1A' / rydberg, TBE 7.0390 eV, prediction 6.2544 eV, signed error -0.7846 eV.
- selected: imidazole, QUEST target 0 ^1A'' / rydberg, TBE 5.6950 eV, prediction 4.9901 eV, signed error -0.7049 eV.
- std2_20: imidazole, QUEST target 2 ^1A'' / rydberg, TBE 6.5030 eV, prediction 5.4091 eV, signed error -1.0939 eV.
- std2_20: imidazole, QUEST target 5 ^1A' / rydberg, TBE 7.0390 eV, prediction 6.0324 eV, signed error -1.0066 eV.
- std2_20: imidazole, QUEST target 0 ^1A'' / rydberg, TBE 5.6950 eV, prediction 4.8282 eV, signed error -0.8668 eV.

## Transition families

| Basis / family | Common / requested | Original MAE / eV | Selected MAE / eV | std2 MAE / eV |
| --- | ---: | ---: | ---: | ---: |
| aug-cc-pVDZ / npi | 6 / 6 | 0.2466 | 0.1218 | 0.3289 |
| aug-cc-pVDZ / ppi | 4 / 7 | 0.1780 | 0.0925 | 0.2778 |
| aug-cc-pVDZ / rydberg | 8 / 8 | 0.5908 | 0.4696 | 0.6197 |
| aug-cc-pVTZ / npi | 5 / 6 | 0.2260 | 0.1249 | 0.3433 |
| aug-cc-pVTZ / ppi | 4 / 7 | 0.1280 | 0.0943 | 0.2870 |
| aug-cc-pVTZ / rydberg | 8 / 8 | 0.6282 | 0.5057 | 0.6642 |

The means are conditional on successful assignment. Unresolved valence targets limit the coverage and may affect apparent accuracy; no global superiority is claimed. Individual regressions greater than 0.10 eV remain:

- thymine_pbe0_avdz, QUEST target 2 (rydberg): signed error +0.0594 -> +0.2028 eV.
- cytosine_pbe0_avtz, QUEST target 0 (ppi): signed error +0.0071 -> +0.1596 eV.
- thymine_pbe0_avtz, QUEST target 2 (rydberg): signed error +0.0346 -> +0.1791 eV.

## Basis comparison on the same targets

- aug-cc-pVDZ: 17 common targets with reliable cross-basis transition-density matching; selected MAE 0.2787 eV.
- aug-cc-pVTZ: 17 common targets with reliable cross-basis transition-density matching; selected MAE 0.2969 eV.

## State-level data

All requested targets, missing assignments and energy/intensity predictions are in `states.csv` and `summary.json`. No nearest-reference-energy assignment is used. Exact symmetry and fixed character thresholds/family ordinals are used. Cs projectors include atom permutations; standard yz-plane C2v cases use strict irrep equality. See per-molecule protocols for details.

## Numerical scope

All final spectra retain every supplied virtual. Reduced 50/100 eV windows are diagnostics against the full result, not universal cutoffs. Per-state energy, oscillator strength and overlap criteria determine acceptance. Cross-basis transition-density overlaps audit correspondence; they are not determinant overlaps. std2 cutoffs 15/20 eV refer to configuration screening, not the virtual windows.

- cytosine_pbe0_avdz: 6/7 selected assignments; full virtuals 216; accepted reduced window 100.0 eV.
- cytosine_pbe0_avtz: 6/7 selected assignments; full virtuals 536; accepted reduced window None eV.
- thymine_pbe0_avdz: 7/8 selected assignments; full virtuals 246; accepted reduced window 100.0 eV.
- thymine_pbe0_avtz: 7/8 selected assignments; full virtuals 612; accepted reduced window None eV.
- imidazole_pbe0_avdz: 5/6 selected assignments; full virtuals 143; accepted reduced window 100.0 eV.
- imidazole_pbe0_avtz: 4/6 selected assignments; full virtuals 357; accepted reduced window None eV.

## Reproduction

Run `tools/qualification/qualify_tda_frozen_validation.py --system SYSTEM` on Oracle. Raw reference, eigenvector NPZ files, SCF checkpoints and std2 logs remain in `/example/compute-workspace/MATRIX-runs/tda-frozen-validation-20261022-v1`. Run the same script with `--refresh-assignments` to apply the documented Cs projector classifier to archived vectors. Summarize on Oracle with `summarize_tda_frozen_validation.py --basis-overlap`, then copy JSON/CSV here. No production derivatives are changed.

QUEST source: https://github.com/pfloos/QUESTDB/tree/460482bcc6231dab41fe32188dc43959a7c2bdaa ; redistributed reference inputs under CC BY-SA 4.0 (license included).
