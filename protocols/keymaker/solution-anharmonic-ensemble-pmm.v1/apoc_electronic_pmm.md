# Electronic PMM through LINK and APOC

For the current indole application, use the user-approved
[common-reference version 2](../apoc-common-reference-pmm.v2/README.md).
This earlier local-reference record is retained to reproduce its archived data.

This application reuses the frozen KeyMaker MD, CYPHER cluster membership and
populations. It does not change `solution-anharmonic-ensemble-pmm.v1`, invent
vibrational fields, relabel an electronic model as an anharmonic model, or alter
an existing scientific protocol. The electronic tool chain is:

**KeyMaker sampling/grouping → LINK electronic backend → APOC-PMM → CYPHER ensemble.**

LINK owns backend acquisition and checkpoint transport. In particular,
`matrix_link.electronic_pmm.export_gdv_pmm_reference` calls GDV's native
checkpoint utilities through the internal MATRIX-Gaussian library. That library
is not an independent user-facing tool. APOC owns `ElectronicPMMReference`,
`evaluate_electronic_pmm`, `evaluate_pmm_ensemble` and the executable
`matrix-apoc pmm`. The old projected-charge GFN2 interface imports the same APOC
owner, preserving the established saccharin route. TRINITY remains the owner of
subsequent nuclear/vibronic spectral assembly.

## Fixed-reference electronic model

Use all declared signed restricted-singlet TDA vectors and native orbitals in
one fixed geometry/basis. The reference subtraction is exact at the sampled
representative. The atomic potential operator is the existing symmetrized
Mulliken projection, `-S(mu,nu)*(selector(mu)+selector(nu))/2`. Its contraction
with particle-minus-hole TDA densities yields excitation-energy differences
relative to the frozen SCF ground state, including off-diagonal matrix elements.
Rediagonalize the retained matrix; do not shift independent roots by scalars.
This approximation freezes orbitals and the TDA kernel and is not an exact
spatial Coulomb integral or a relaxed-density response.

Native GDV vectors are recovered in full precision from the retained checkpoint,
using its native record directory and binary-array export. Verify singlet
normalization/orthogonality, X+Y=X−Y, frozen occupied/virtual mapping, independent
native excitation energies, MO coefficients and the native unrelaxed state
density. Never reconstruct the operator from thresholded printed coefficients.
The initial implementation rejects unsupported fragmented native records and
incomplete orbital bases rather than making an undocumented guess.

Keep quantum membership fixed. Whole neutral external waters may vary in number
between the four pre-existing baths; supply their complete native TIP3P-FB
charges explicitly, with unchanged total charge and solvent model. Preserve the
MD-to-Angstrom conversion used for the original exported references and the
backend's bohr convention. Check the representative correction numerically.

## Indole application and independent controls

Retain the six existing clusters, 4,000 frames, H20/jun-cc-pVTZ, eight singlet
roots and all original GDV thresholds/quadrature. No new MD or clustering is
performed. Evaluate every member, retaining original population weights. Report
within-cluster means and standard deviations and separate replica averages;
frame count alone is not a statistical convergence certificate.

Before inspecting electronic errors, select exactly two nonrepresentative
members per cluster: the median and maximum descriptor distance from the
sampled representative, with deterministic chronological index tie-breaking.
The resulting twelve native GDV TDA controls keep every original numerical
setting, read completed representative orbitals/root vectors as guesses, and run
only on the authorized remote hosts. Follow physical state identity with the
complete transition-density fingerprints. Compare frame-minus-representative
fluctuations for each state; report signed errors and mean absolute errors.
A sampled comparison supports only those controls, not an all-frame electronic
accuracy claim. The immutable GFN2 adaptive-clustering certificate is not applied
to this fixed-six-cluster research comparison.

Reproduction scripts in `examples/indole_explicit_solvent/`:
`prepare_gdv_pmm_controls.py`, `export_gdv_pmm_references.py`,
`evaluate_gdv_pmm_ensemble.py`, `compare_gdv_pmm_controls.py`,
`run_gdv_pmm_control_comparison.py` and `collect_gdv_pmm_controls.py`. Current inputs, source identities and numerical
reports are in `docs/research/mr_pbe/indole_gdv_pmm_20261224/`.
