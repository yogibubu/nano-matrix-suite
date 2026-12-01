# Uracil application: vertical-energy validation and experimental band comparison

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

## Experimental band comparison

The primary reference is the gas-phase UV absorption measurement reported by
Mayer, Picconi, Robinson and Gühr, *Chemical Physics* **558**, 111500 (2022),
[DOI: 10.1016/j.chemphys.2022.111500](https://doi.org/10.1016/j.chemphys.2022.111500).
The publisher's Results section places the first strong uracil band around
**245 nm**, approximately **5.06 eV**. This is a band maximum, not a measured
vertical electronic-state energy. A numerical uncertainty, digital absorption
curve, absolute experimental oscillator strengths and cell temperature were
not recovered from the accessible source. No such data are invented.

The calculations use the fixed selected prescription, original Ohno J/K and
`a_response=0.9*a_ground`, with no parameter refit. To display spectra, every
vertical transition is broadened with the same Gaussian sigma=0.10 eV in
energy; no shift is fitted. Each display curve is normalized to its own first
band maximum. This is **not a vibronic or thermal spectrum calculation**.

| Imported ground-state reference | Original lambda=1 maximum / nm | Selected lambda=0.9 maximum / nm | std2 maximum / nm |
| --- | ---: | ---: | ---: |
| B3LYP/aug-cc-pVDZ Cartesian | 245.2 | 239.1 | 244.3 |
| PBE0/aug-cc-pVDZ Cartesian | 240.1 | 232.8 | 243.2 |
| PBE0/aug-cc-pVTZ Cartesian | 236.2 | 229.3 | 243.4 |

**For this static band-maximum comparison, the factor 0.9 worsens agreement
with the measured first band relative to lambda=1.** Improving agreement
with QUEST theoretical vertical energies is not equivalent to improving
agreement with the measured absorption maximum. This application therefore
does not establish experimental improvement from the selected scaling.
The absence of vibronic structure prevents treating the numerical band
displacements as errors in vertical electronic-state energies. Conversely,
the good static agreement of one curve with the measured maximum is not a
validation of its full vibronic profile. No parameter is changed in response
to this one molecule.

![Experiment-first comparison](uracil_experimental_comparison.png)

The dashed line is the published approximate band maximum, **not a fabricated
experimental curve**. The orange std2 curve is reconstructed with its
eigenvectors and the same AO dipole operator; native printed oscillator
strengths are stored separately and agree to printing precision for the
first bright transition. Ground-state orbitals are identical between response
models for each panel. std2 uses its method-specific kernel and the original
ground-state exchange fraction, rather than our factor 0.9.

## Molecule, fixed protocol and electronic assignments

Uracil was absent from the preceding imported-TDA calibration and external
excitation sets; its use in unrelated ground-state benchmarks does not enter
this application. The frozen QUEST geometry is the neutral diketo molecule,
12 atoms, in the Cs plane. New B3LYP and PBE0/aug-cc-pVDZ Cartesian ground
states and one PBE0/aug-cc-pVTZ Cartesian reference were computed on Oracle.
No geometry was optimized and no parameters were tuned to the molecule.

Six singlet targets were fixed before calculation: two n-to-pi*, three
pi-to-pi* and the first A'' Rydberg target. Symmetry/character and ordinal
within each family determine assignments; energy proximity to a reference
is never used. Five targets are resolved consistently. The third pi-to-pi*
target does not satisfy the fixed compact-valence classifier and remains
unresolved in all three references. It is excluded from state-matched error
means, but all computed sticks are retained in the spectral figures.

The selected first bright pi-to-pi* transitions are:

| Reference | Vertical energy / eV | Oscillator strength |
| --- | ---: | ---: |
| B3LYP/AVDZ | 5.1842 | 0.1999 |
| PBE0/AVDZ | 5.3259 | 0.2213 |
| PBE0/AVTZ | 5.4073 | 0.2083 |

These strengths are calculated quantities. No experimental absolute strength
comparison is claimed from the peak-position source.

## Numerical convergence and basis check

All final reported spectra use every supplied virtual: 207 for AVDZ and 511
for AVTZ. Reduced windows are measured from the HOMO. Against the full-space
results, each tracked target must satisfy energy error <=0.01 eV, strength
error <=`1e-4 + 0.01*max(abs(f_window),abs(f_full))`, overlap >=0.9 and a
two-sided assignment margin >=0.1. All larger tested windows must also pass
before a reduced window is recommended.

| Reference | Full virtuals | Virtuals at 100 eV | Maximum energy difference at 100 eV / eV | Both energy and intensity accepted? |
| --- | ---: | ---: | ---: | --- |
| B3LYP/AVDZ | 207 | 188 | 0.00166 | yes |
| PBE0/AVDZ | 207 | 186 | 0.00183 | yes |
| PBE0/AVTZ | 511 | 314 | 0.00714 | no: intensity criterion fails |

At 75 eV the AVDZ energies already meet 0.01 eV, but bright-state strengths
still fail the declared tolerance. The 100 eV agreement for AVDZ must not be
transferred to AVTZ. Use the supplied full space for AVTZ in this study.
The largest newly computed eigenvector residual is 2.31e-11 hartree.

Across PBE0 bases, state correspondence is independently checked using AO
cross-overlap integrals and the resulting unnormalized transition-density
overlaps. These are not many-electron determinant overlaps. All five assigned
states have overlaps 0.9937--0.9994 and large matching margins. AVDZ-to-AVTZ
energy changes range from -0.0315 to +0.0814 eV. The first bright transition
changes by +0.0814 eV and its strength by -0.0131. The experimental band
displacement is therefore not explained by a root switch between bases.

Native std2 calculations use configuration cutoffs 15 and 20 eV with up to
48 eigenvectors. The maximum assigned-state energy change is 0.0055 eV;
the maximum printed-strength change is 0.0057. These configuration cutoffs
are not the HOMO-referenced virtual windows of the imported model. std2
energies and amplitudes are model comparisons, not experimental truth.

The first AVTZ attempt exposed an inconsistent AO linear-dependency export.
It was restarted from its ground-state checkpoint with a consistent 1e-10
overlap eigenvalue threshold. All 540 canonical orbitals are retained in the
final AVTZ reference. Initial logs/status are preserved; the final reference
passes overlap/Fock consistency and physical-density checks. No production
package source was modified to handle this calculation.

## Aggregate correlated vertical-energy benchmark

QUEST TBE and LR-CCSD/AVTZ strengths are retained as independent **theoretical**
controls. The six frozen TBE values are 4.935, 5.381, 6.052, 6.287, 6.312 and
6.736 eV. The last target remains unresolved as described above. These are
not TDA-DFT energies and are not relabeled experimental band positions.

| Reference | Original Ohno lambda=1 MAE / eV | Selected lambda=0.9 MAE / eV | std2 (20 eV) MAE / eV |
| --- | ---: | ---: | ---: |
| B3LYP/AVDZ | 0.3324 | 0.2493 | 0.3542 |
| PBE0/AVDZ | 0.2116 | 0.1362 | 0.3001 |
| PBE0/AVTZ | 0.1752 | 0.1172 | 0.2946 |

Each row compares the same five assigned targets with reliable cross-model
overlap matches. Means do not imply uniform improvement: for example, the
PBE0/AVDZ Rydberg absolute error increases from 0.0854 to 0.2555 eV under
the factor 0.9. The correlated benchmark supports a mean vertical-energy improvement. The static band comparison cannot resolve the missing vibronic contribution.

![Secondary theoretical control](uracil_stick_comparison.png)

## Artifacts and reproduction

- `experimental_reference.json`: primary-source citation, approximate measured
  maximum, unavailable experimental quantities and fixed display broadening.
- `protocol.json`: predeclared molecule, geometry, methods, six electronic
  targets, parameter and numerical tolerances. The user's experiment-first
  steering is reflected in the separate experimental reference and summary.
- `inputs/`: unchanged QUEST metadata and geometry, with CC BY-SA 4.0 license
  and input hashes; QUEST commit 460482bcc6231dab41fe32188dc43959a7c2bdaa.
- `results/*/result.json`: full energies/intensities, character descriptors,
  assignments, window scans, std2 spectra and numerical checks.
- `basis_overlap.json`: cross-basis state audit.
- `summary.json`: primary experimental band comparison and explicitly named
  secondary theoretical metrics, with all state-level data.
- `execution_provenance.json`, `initial_batch_status.json`, `status.json`:
  environment/source hashes and initial/final calculation status.

The production source snapshot is commit c609f5455. Calculations and raw
orbital/eigenvector archives are preserved at
`/example/compute-workspace/MATRIX-runs/tda-uracil-application-20261022-v1` on Oracle.
The existing `/example/compute-workspace/.venvs/matrix/bin/python` environment is used.
Run `tools/qualification/qualify_tda_uracil_application.py`, followed by
`tools/qualification/summarize_tda_uracil_application.py --basis-overlap --plot`.
No production defaults, original TDA-XTB derivatives or manuscript are changed
by this application. A digital experimental spectrum and a suitable vibronic
profile are needed to extend the present peak-position comparison to a
quantitative validation of band shape and measured intensities.
