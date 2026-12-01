# Effective exchange in the imported-orbital TDA response

## Scope and conclusion

Oracle calculations on 2026-10-22 vary **only** the response exchange fraction:

\[
A=\Delta\epsilon+2J-a_X^{\rm response}K,\qquad
a_X^{\rm response}=\lambda a_X^{\rm ground}.
\]

Both J and K retain the original exponent-two Ohno radial interaction.
The ground-state Fock, canonical orbitals and energies, basis, geometry and
atomic hardnesses are unchanged. No Gaussian/erf interaction, orbital shift,
backend ERI, geometry derivative or new production default is introduced.
The ground-state fractions are 0.20 (B3LYP) and 0.25 (PBE0).

**A modest reduction of response exchange is promising. It does not justify
declaring a universal final parameter.** The conservative training-derived
candidate improves the external pooled MAE by 0.0419 eV (8.1%), and the
molecule-averaged error decreases for each of the eight external molecules.
One external state narrowly fails the pre-existing accurate-state guard.

## Actual rediagonalization results

All rows below compare the same 30 training states and 34 externally assigned
states. Units are eV; eight of the original 42 external target assignments
remain unresolved, as in the preceding study.

| Response scale lambda | Training MAE | External MAE | External accurate-state guard failures |
| ---: | ---: | ---: | ---: |
| 0.0000 | 1.4859 | 1.2668 | 6 |
| 0.5000 | 0.7037 | 0.6333 | 6 |
| 0.7500 | 0.5276 | 0.4615 | 6 |
| 0.84388932 | 0.4768 | 0.4377 | 5 |
| 0.95431468 | 0.4895 | 0.4724 | 1 |
| **1.0000 (original)** | **0.5273** | **0.5143** | **0** |
| 1.2500 | 0.8882 | 0.8163 | 6 |
| 1.5000 | 1.2883 | 1.1626 | 6 |
| 2.0000 | 2.1611 | 1.9247 | 6 |

The two non-round candidate scales were determined exclusively from training
data, using a molecule-weighted least-squares objective and first-order
Hellmann–Feynman slopes at lambda=1. The guarded candidate additionally limits
the increase of absolute error to 0.10 eV for training states whose original
absolute error is at most 0.15 eV. The table reports full rediagonalizations,
not linearized predictions. These are candidates, not an exhaustive nonlinear
parameter optimization. Seven training guards fail for lambda=0.84388932;
none fails for lambda=0.95431468.

The guarded candidate corresponds to response fractions 0.190862936 for
B3LYP and 0.238578670 for PBE0. Ground-state fractions remain unchanged.

### Conservative candidate by external state family

| Family | States | Original MAE | lambda=0.95431468 MAE |
| --- | ---: | ---: | ---: |
| n to pi* | 14 | 0.1892 | 0.1344 |
| pi to pi* | 10 | 0.6371 | 0.6303 |
| Rydberg | 8 | 0.8893 | 0.8305 |
| Charge transfer | 2 | 0.6760 | 0.6172 |

B3LYP external MAE changes from 0.5642 to 0.5168 eV; PBE0 from 0.4645 to
0.4281 eV. Reducing exchange raises the tracked excitation energies. At the
conservative candidate the mean shifts are +0.0835 eV (n to pi*), +0.0721 eV
(pi to pi*), +0.0589 eV (Rydberg) and +0.0588 eV (charge transfer).

### Failure that must remain visible

Nitrobenzene/PBE0, the first A2 n-to-pi* target, has TBE 3.926 eV.
Its prediction changes from 3.928418 to 4.029025 eV. The absolute error rises
from 0.002418 to 0.103025 eV, an increase of 0.100606 eV. This narrowly exceeds
the 0.10 eV guard. Its amplitude overlap with the original state is 0.999974,
so the deterioration is not a root-assignment mistake. No parameter was
adjusted to hide this external exception.

Large exchange fractions can produce negative excitation roots: one root in
nitroxyl/PBE0 at lambda=1.5, and one each in nitroxyl/B3LYP,
nitroxyl/PBE0 and thiopropynal/PBE0 at lambda=2. Such roots are reported without
clipping. Their presence cautions against indiscriminate increases of exchange.

## Numerical and provenance details

- 32 references: eight training and eight external species, each with B3LYP
  and PBE0, all aug-cc-pVDZ Cartesian. No SCF was repeated for this study.
- Every supplied virtual is retained. Eight new scales per reference give
  256 full-space TDA solves; lambda=1 reuses the validated original spectra.
- A pool of up to 32 roots is solved, extending at least 12 ranks beyond the
  largest requested baseline target. All 64 assigned targets remain reliably
  matched at all nine scales.
- Root matching uses absolute amplitude overlap at least 0.7 and a two-sided
  margin at least 0.1. The previously fixed symmetry/character assignments
  identify the targets; no nearest-TBE-energy matching is used.
- Maximum newly computed eigenvector residual: 3.40001e-11 hartree.
- The external set was used in the preceding radial-profile study. These are
  exploratory sensitivity results on a reused external set, not a fresh blind
  test or evidence of universal transferability.
- Original QUEST metadata and geometries, commit and CC BY-SA 4.0 attribution
  are in `../tda_jk_finalization_20261022/protocol.json` and its `inputs/`.

`protocol.json` freezes the scan and training-derived candidates;
`cases/*/result.json` records energies, assignments, overlaps and residuals;
`summary.json` gives all state-by-state shifts, guards and molecule changes.
`status.json` confirms successful completion of all 32 references.

## Reproduction

The isolated Oracle root is
`/example/compute-workspace/MATRIX-runs/tda-jk-qualification-20261022-v1`.
The existing `/example/compute-workspace/.venvs/matrix/bin/python` environment is used.
Run `tools/qualification/qualify_tda_effective_exchange.py` there, then
`tools/qualification/summarize_tda_effective_exchange.py --plot`.
The first script reads the frozen reference archives in the preceding studies;
their paths are explicit in `qualify_tda_jk_references.py`.
Production requires neither PySCF nor std2. No production source was modified
for this response-exchange scan.

![Response exchange sensitivity](exchange_sensitivity.png)
