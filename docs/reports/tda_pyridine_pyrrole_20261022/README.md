# Frozen imported-reference validation

Parameters: original Ohno J/K, a_response=0.9*a_ground. No fitting.

Systems: pyridine, pyrrole. Every singlet target in the frozen QUEST records is retained. Per-target correlated TBE methods and LR-CC intensity levels are recorded in each protocol; neither refers to experimental band maxima. Requested pyridine/pyrrole diagnostic with frozen parameters; emphasize maximum absolute errors and state coverage, not only MAE. Pyrrole entered prior imported-reference exploration and is not an independent holdout.

| Basis / molecule | Common / requested | Original MAE / eV | Selected MAE / eV | std2 MAE / eV |
| --- | ---: | ---: | ---: | ---: |
| aug-cc-pVDZ / ALL | 18 / 21 | 0.6900 | 0.5834 | 0.7068 |
| aug-cc-pVDZ / pyridine | 11 / 14 | 0.6865 | 0.5560 | 0.7102 |
| aug-cc-pVDZ / pyrrole | 7 / 7 | 0.6955 | 0.6263 | 0.7016 |
| aug-cc-pVTZ / ALL | 16 / 21 | 0.7145 | 0.5910 | 0.7196 |
| aug-cc-pVTZ / pyridine | 11 / 14 | 0.5651 | 0.4632 | 0.5800 |
| aug-cc-pVTZ / pyrrole | 5 / 7 | 1.0431 | 0.8721 | 1.0267 |

## Maximum errors (primary diagnostic)

Maximum errors below apply to the common assigned subset. Missing assignments prevent claiming an error bound for every requested state. No parameter is changed.

| Basis / molecule | Original max / eV | Selected max / eV | std2 max / eV |
| --- | ---: | ---: | ---: |
| aug-cc-pVDZ / ALL | 1.2075 | 1.0155 | 1.1444 |
| aug-cc-pVDZ / pyridine | 1.0395 | 0.8860 | 1.0912 |
| aug-cc-pVDZ / pyrrole | 1.2075 | 1.0155 | 1.1444 |
| aug-cc-pVTZ / ALL | 1.4088 | 1.2164 | 1.3657 |
| aug-cc-pVTZ / pyridine | 1.1071 | 0.9509 | 1.1525 |
| aug-cc-pVTZ / pyrrole | 1.4088 | 1.2164 | 1.3657 |

### Worst states: aug-cc-pVDZ

- original: pyrrole, QUEST target 6 ^1B_2 / rydberg, TBE 6.8320 eV, prediction 5.6245 eV, signed error -1.2075 eV.
- original: pyridine, QUEST target 7 ^1B_2 / rydberg, TBE 7.4040 eV, prediction 6.3645 eV, signed error -1.0395 eV.
- original: pyrrole, QUEST target 1 ^1B_1 / rydberg, TBE 5.9900 eV, prediction 4.9736 eV, signed error -1.0164 eV.
- selected: pyrrole, QUEST target 6 ^1B_2 / rydberg, TBE 6.8320 eV, prediction 5.8165 eV, signed error -1.0155 eV.
- selected: pyridine, QUEST target 7 ^1B_2 / rydberg, TBE 7.4040 eV, prediction 6.5180 eV, signed error -0.8860 eV.
- selected: pyrrole, QUEST target 1 ^1B_1 / rydberg, TBE 5.9900 eV, prediction 5.1446 eV, signed error -0.8454 eV.
- std2_20: pyrrole, QUEST target 6 ^1B_2 / rydberg, TBE 6.8320 eV, prediction 5.6876 eV, signed error -1.1444 eV.
- std2_20: pyridine, QUEST target 7 ^1B_2 / rydberg, TBE 7.4040 eV, prediction 6.3128 eV, signed error -1.0912 eV.
- std2_20: pyrrole, QUEST target 1 ^1B_1 / rydberg, TBE 5.9900 eV, prediction 5.0035 eV, signed error -0.9865 eV.

### Worst states: aug-cc-pVTZ

- original: pyrrole, QUEST target 6 ^1B_2 / rydberg, TBE 6.8320 eV, prediction 5.4232 eV, signed error -1.4088 eV.
- original: pyridine, QUEST target 7 ^1B_2 / rydberg, TBE 7.4040 eV, prediction 6.2969 eV, signed error -1.1071 eV.
- original: pyrrole, QUEST target 1 ^1B_1 / rydberg, TBE 5.9900 eV, prediction 4.9035 eV, signed error -1.0865 eV.
- selected: pyrrole, QUEST target 6 ^1B_2 / rydberg, TBE 6.8320 eV, prediction 5.6156 eV, signed error -1.2164 eV.
- selected: pyridine, QUEST target 7 ^1B_2 / rydberg, TBE 7.4040 eV, prediction 6.4531 eV, signed error -0.9509 eV.
- selected: pyrrole, QUEST target 1 ^1B_1 / rydberg, TBE 5.9900 eV, prediction 5.0763 eV, signed error -0.9137 eV.
- std2_20: pyrrole, QUEST target 6 ^1B_2 / rydberg, TBE 6.8320 eV, prediction 5.4663 eV, signed error -1.3657 eV.
- std2_20: pyridine, QUEST target 7 ^1B_2 / rydberg, TBE 7.4040 eV, prediction 6.2515 eV, signed error -1.1525 eV.
- std2_20: pyrrole, QUEST target 1 ^1B_1 / rydberg, TBE 5.9900 eV, prediction 4.9401 eV, signed error -1.0499 eV.

## Transition families

| Basis / family | Common / requested | Original MAE / eV | Selected MAE / eV | std2 MAE / eV |
| --- | ---: | ---: | ---: | ---: |
| aug-cc-pVDZ / npi | 2 / 3 | 0.2167 | 0.0364 | 0.2063 |
| aug-cc-pVDZ / ppi | 4 / 6 | 0.3021 | 0.3912 | 0.3275 |
| aug-cc-pVDZ / rydberg | 12 / 12 | 0.8982 | 0.7386 | 0.9167 |
| aug-cc-pVTZ / npi | 2 / 3 | 0.2042 | 0.0279 | 0.2024 |
| aug-cc-pVTZ / ppi | 2 / 6 | 0.2019 | 0.3700 | 0.1870 |
| aug-cc-pVTZ / rydberg | 12 / 12 | 0.8850 | 0.7217 | 0.8945 |

The means are conditional on successful assignment. Unresolved valence targets limit the coverage and may affect apparent accuracy; no global superiority is claimed. Individual regressions greater than 0.10 eV remain:

- pyridine_pbe0_avdz, QUEST target 1 (ppi): signed error +0.3415 -> +0.5111 eV.
- pyrrole_pbe0_avdz, QUEST target 4 (ppi): signed error +0.0297 -> +0.2194 eV.
- pyrrole_pbe0_avdz, QUEST target 5 (ppi): signed error +0.0100 -> +0.1839 eV.
- pyridine_pbe0_avtz, QUEST target 1 (ppi): signed error +0.3685 -> +0.5350 eV.
- pyridine_pbe0_avtz, QUEST target 6 (ppi): signed error +0.0352 -> +0.2051 eV.

## Basis comparison on the same targets

- aug-cc-pVDZ: 13 common targets with reliable cross-basis transition-density matching; selected MAE 0.6264 eV.
- aug-cc-pVTZ: 13 common targets with reliable cross-basis transition-density matching; selected MAE 0.6797 eV.

## State-level data

All requested targets, missing assignments and energy/intensity predictions are in `states.csv` and `summary.json`. No nearest-reference-energy assignment is used. Exact symmetry and fixed character thresholds/family ordinals are used. Cs projectors include atom permutations; standard yz-plane C2v cases use strict irrep equality. See per-molecule protocols for details.

## Numerical scope

All final spectra retain every supplied virtual. Reduced 50/100 eV windows are diagnostics against the full result, not universal cutoffs. Per-state energy, oscillator strength and overlap criteria determine acceptance. Cross-basis transition-density overlaps audit correspondence; they are not determinant overlaps. std2 cutoffs 15/20 eV refer to configuration screening, not the virtual windows.

- pyridine_pbe0_avdz: 11/14 selected assignments; full virtuals 174; accepted reduced window 100.0 eV.
- pyridine_pbe0_avtz: 11/14 selected assignments; full virtuals 434; accepted reduced window None eV.
- pyrrole_pbe0_avdz: 7/7 selected assignments; full virtuals 152; accepted reduced window 100.0 eV.
- pyrrole_pbe0_avtz: 5/7 selected assignments; full virtuals 382; accepted reduced window None eV.

## Reproduction

Run `tools/qualification/qualify_tda_frozen_validation.py --system SYSTEM` on Oracle. Raw reference, eigenvector NPZ files, SCF checkpoints and std2 logs remain in `/example/compute-workspace/MATRIX-runs/tda-pyridine-pyrrole-20261022-v1`. Run the same script with `--refresh-assignments` to apply the documented Cs projector classifier to archived vectors. Summarize on Oracle with `summarize_tda_frozen_validation.py --basis-overlap`, then copy JSON/CSV here. No production derivatives are changed.

QUEST source: https://github.com/pfloos/QUESTDB/tree/460482bcc6231dab41fe32188dc43959a7c2bdaa ; redistributed reference inputs under CC BY-SA 4.0 (license included).
