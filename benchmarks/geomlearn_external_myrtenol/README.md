# Myrtenol conformer validation

This benchmark uses Uribe et al., *J. Chem. Phys.* **161**, 014307 (2024),
[Supplement 1](https://doi.org/10.60893/figshare.jcp.26047621.v1). Table S2
reports semiexperimental equilibrium rotational constants obtained from
experimental ground-state constants and B3 vibrational corrections. The three
conformers compared here are `ac+,a`, `ac-,a`, and `s,a`; their rDSD Cartesian
geometries are extracted from pp. S24-S26 and used **only as initial guesses**.

KeyMaker optimizes each starting structure with the resident MATRIX-GFN2
calculator (NN disabled). The saved global PCS2+BDPCS3 geometry model then
corrects bond lengths and valence angles and realizes a new Cartesian geometry.
Equilibrium rotational constants are computed for the raw and corrected
structures with the same nano-MATRIX isotope masses. The corrected structure
is not an XTB stationary point.

| Conformer | SE A/B/C (MHz) | XTB A/B/C (MHz) | Corrected A/B/C (MHz) | MAE XTB → corrected (MHz) |
|---|---|---|---|---|
| ac+,a | 1605.3/978.5/834.4 | 1615.52/986.76/837.48 | 1613.23/980.45/833.88 | 7.19 → 3.47 |
| ac-,a | 1719.9/877.3/808.1 | 1717.42/893.82/818.21 | 1715.57/886.19/812.78 | 9.70 → 5.97 |
| s,a | 1906.2/817.1/767.2 | 1914.37/828.05/776.60 | 1911.29/823.84/773.94 | 9.51 → 6.19 |

The mean three-axis MAE falls from 8.80 to 5.21 MHz. These are **conformer
holdouts, not molecule holdouts**: a fourth myrtenol conformer (`ac+,g-`) is
present in training. They do not establish transferability to unseen molecular
graphs. The saved internal held-out split has 37 geometries, with bond MAE
0.00525 → 0.00249 Å and angle MAE 0.583 → 0.366 degrees. Only two held-out
geometries contain geometrically identified intramolecular hydrogen-bond
candidates (glycidol and peroxyformic acid); their angle MAE is 0.876 →
0.494 degrees. This sample is too small to certify hydrogen-bond performance.

`validation.json` contains unrounded constants, optimization counts, and the
internal held-out stratification. The run directories contain optimizer
summaries and the corrected XYZ/report for each conformer.

To regenerate the XYZ files, download the SI PDF, run `pdftotext -layout`, and
pass the resulting text to `extract_si_geometries.py`. Then optimize each XYZ
with the KeyMaker MATRIX-GFN2 Cartesian preoptimization used in
`tools/validation/run_lcb26_keymaker_gfn2_geometries.py`. Finally run
`validate.py` from an activated nano-MATRIX environment.
