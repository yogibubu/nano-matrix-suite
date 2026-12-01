# Independent J/K profile qualification: experimental comparison

The frozen protocol compares original exponent-two Ohno interactions with
Gaussian/erf replacements of exchange only or both Coulomb and exchange.
It uses fixed imported B3LYP/PBE0 orbitals and frozen QUEST targets, never
backend two-electron response integrals as production inputs.

The fitted exchange-only profile gives external MAE 0.5177 eV versus
0.5143 eV for original Ohno and is not adopted. Independent J/K replacement
gives 0.5076 eV, a small reduction, but is also not adopted. Historical
`gates` in `summary.json` record the predeclared numerical qualification
criteria; their `promoted` field does not describe the final model selection.
Thirty calibration and 34 of 42 external targets are assigned. Twenty of the
30 calibration states have negligible atomic-monopole Coulomb contributions,
which cannot be repaired by a radial J replacement alone.

The selected model retains original Ohno for both J and K, and instead uses
`a_response=0.9*a_ground`. Its results and individual regressions are in
`../tda_long_range_exchange_20261022/README.md`; the subsequent joint SR/LR
comparison is in `../tda_joint_range_exchange_20261022/README.md`. No fitted
Gaussian/erf preset or range separation is selected by the new ground-state
fraction constructor.

`protocol.json` freezes the split and criteria, `inputs/` preserves QUEST
metadata/geometries and its CC BY-SA 4.0 license, `training_assignments.json`
and `training_data.json` record calibration identities and matrix-element
weights, and `frozen_profiles.json` records coefficients fixed before the
initial external evaluation. `holdout/` and `evaluation/` contain state-level
results. The full orbital archives remain in the documented isolated Oracle
calculation roots. `numerical_contracts.json` records the earlier operator
checks; it does not validate the physical accuracy of the fitted profiles.
