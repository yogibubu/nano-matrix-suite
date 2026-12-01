# Simple extent correction to vertical imported TDA energies

## Definition

In atomic units, `delta_omega=c*a_response*max(1/sigma_h - 1/sigma_p,0)`, with state radii from the complete hole/particle density matrices. Both radii have the same length unit. The model uses one nonnegative empirical coefficient and only electronic dipoles plus the AO r^2 matrix. There is no automatic assignment, parameter selection or modification of the TDA solver.

The minimax coefficient on the three predefined aromatic molecules is **c=0.5243166806**. This model was formulated after inspecting the existing data. Neither the controls nor whole-molecule cross-validation constitutes a fresh blind benchmark.

| Molecule | Rydberg states | Original maximum / eV | Corrected maximum / eV |
| --- | ---: | ---: | ---: |
| pyridine | 7 | 0.9509 | 0.6206 |
| pyrrole | 5 | 1.2164 | 0.6206 |
| imidazole | 4 | 0.9543 | 0.2381 |
| cytosine | 1 | 0.4846 | 0.0815 |
| thymine | 3 | 0.4354 | 0.6139 |
| uracil | 1 | 0.2240 | 0.6994 |

The coefficient is fitted only on pyridine, pyrrole and imidazole (16 states). Cytosine, thymine and uracil supply five controls excluded from fitting. The reported maxima apply to assigned Rydberg targets; missing valence assignments in the underlying studies do not become resolved by this correction.

## Maximum errors and transferability

- All 21 Rydberg states: 1.2164 -> 0.6994 eV.
- Five control states: 0.4846 -> 0.6994 eV.
- Leave one entire molecule out: maximum prediction error 0.8512 eV; MAE 0.3232 eV.

The overall maximum improves while uracil and thymine deteriorate. No universal coefficient or automatic production correction is selected. Positive inverse-radius shifts cannot correct an already overestimated state. The simple size indicator is useful, but size alone does not determine the sign and magnitude of the physical error.

## Numerical validation on Oracle

The API reproduces archived density variances to 2.7e-12 bohr squared. Translation, rigid rotation, MO phases and full virtual-space rotations change radii by less than 8e-13 bohr (centroid transformation residual below 1.3e-12 bohr). Off-diagonal density elements are included. Nonselected energies and original amplitudes/strengths remain unchanged. Empty root selection returns original energies. All supplied virtuals are retained in this qualification; no new SCF or backend response ERIs are computed.

## Software and reproduction

The optional NPZ field is `radial_second_moment_ao`; old exports remain valid. Public helpers are `imported_orbital_extents`, `imported_tda_extents` and `correct_imported_tda_extent_energies`. Correction parameters and root indices are explicit. The correction is applied only after the response solve, with fixed root IDs; there is no gradient, Hessian or geometry-optimization route.

Run `tools/qualification/qualify_tda_extent_correction.py` on Oracle using the archived reference folders named in the script. `protocol.json` defines the model and split; `summary.json` includes all targets, missing assignments, folds and checks; `states.csv` provides per-state results. Existing PySCF is used only to export the one-electron r^2 matrix for qualification and is not a production dependency.
