# Full-reference projection, adaptive windows and subspace continuity

Final calculations ran on Oracle in the isolated directory
`/example/compute-workspace/MATRIX-runs/tda-projection-adaptive-20261022-v4`.
The PBE0/AVTZ references and all energy parameters remain fixed: response
exchange 0.225, beta 0.5, original Ohno J/K radial interactions. No fit,
external dependency, imported nuclear derivative or geometry calculation was
introduced. The native derivative calculator is unchanged.

## 1. One full-reference Hamiltonian

The default is now `extent_filter_space="full"`. For an embedding U, the
actual retained K contraction is U.T F_full Q_A F_full U. Filtered virtual
coefficients C_full F_full U supply its atomic charge contractions. Projecting
F and Q_A separately before multiplying would lose complementary-space
contributions. Canonical selections and genuinely noncanonical subspaces use
the same Galerkin contract. The full virtual space agrees with the previous
model; `extent_filter_space="retained"` reproduces the older selection-dependent
filter convention.

Validation on uracil, pyridine and pyrrole:

- largest complete-space energy change: 7.18e-13 eV;
- largest canonical/noncanonical projection error: 5.33e-14 hartree;
- sampled diagonal error: zero;
- largest eigenvector residual in full/40/80 eV comparisons: 2.34e-11 hartree;
- all sampled truncated eigenvalues obey their Galerkin rank lower bounds;
  the smallest upward rank shift is 4.97e-6 eV.

| System | 40 eV virtuals | Max first-12 rank shift / eV | 80 eV virtuals | Max first-12 rank shift / eV |
| --- | ---: | ---: | ---: | ---: |
| Uracil | 160 | 0.026566 | 280 | 0.008838 |
| Pyridine | 152 | 0.036117 | 252 | 0.012033 |
| Pyrrole | 137 | 0.024766 | 223 | 0.007725 |

These are rank-ordered spectrum differences for one projected Hamiltonian,
not a reference-energy-based state assignment or a Rydberg-only accuracy
metric. The older retained-space window data remain archived separately in
`tda_extent_stability_20261022`.

## 2. Adaptive selection

`converge_imported_ohno_tda` now starts at 40 eV, then 80, 160 and 320 eV,
with a full-space fallback. It retains the energy, intensity, overlap,
resource-budget and solver-convergence safeguards. Two stable enlargements
plus a larger confirmation window are required for a truncated-space claim.

All six default-policy runs (lowest 5 and 12 states for three molecules)
finished by `full_space_reached`. At 320 eV there was one stable enlargement,
so the controller did not certify a reduced response before the fallback.
Final virtual counts are 511 (uracil), 434 (pyridine) and 382 (pyrrole).
The largest selected-energy difference from independently solved full-space
roots is 1.39e-12 eV. Thus **this qualification demonstrates conservative
convergence decisions, not a reduction in cost at the strict default
energy/intensity tolerances**. Thresholds were not relaxed after observing
these outcomes. Complete histories and intensity changes are retained.

## 3. State and subspace tracking

`track_imported_tda_states` accepts canonical/projected results and explicit
cross-AO metrics across references. Energy blocks have bounded total width;
chains of small adjacent gaps do not define an arbitrarily large degenerate
manifold. Principal overlaps and external-span margins diagnose a closed
subspace. Independently unique amplitude/margin matches identify roots even
when the surrounding block is unresolved. Ambiguous root correspondences
inside an accepted block use hole/particle density and NTO-spectrum scores;
these do not override failed individual amplitude criteria.

In the controller, complete resolved blocks can converge using sorted energies
and summed oscillator strengths. Individual-root identities remain separate
flags. An unresolved partial block cannot be certified from subspace evidence
alone. Source/candidate eigenvectors, eigenvalues and intensities are never
rotated or changed by tracking.

A controlled 45-degree rotation of each molecule's closest pair preserves the
resolved span while leaving its individual root identities unresolved.
A missing cross-AO metric is rejected, and a nonclosed ambiguous block is
reported unresolved. Re-expression in a rotated complete virtual basis changes
amplitude/density/NTO overlap diagnostics by at most 8.68e-14.

For the archived uracil AVDZ-to-extra-diffuse comparison, the leading
continuation remains root 8 -> 9 (one-based), with amplitude overlap 0.899557,
hole density overlap 0.999766, particle density overlap 0.809507 and
NTO-spectrum overlap 0.999844. The default 0.9 root threshold does not certify
its individual identity. Its surrounding two-state candidate block is not
closed, so the subspace is also unresolved. An explicitly selected 0.7 root
threshold accepts the scalar correspondence, while leaving the block unresolved.
Both outcomes are archived. NTO occupation similarity alone is insufficient
when diffuse particle character changes.

These numerical controls complement LINK/APOC geometry tracking. The new API
is a fixed-geometry imported-response interface, not an imported-Hamiltonian
optimization route. Dense complete-virtual filter preprocessing is explicit;
the native localized calculator's scaling claim is not extended to it.

## Artifacts and reproduction

- `protocol.json`: fixed tolerances, root counts, algorithm conventions and host.
- `summary.json`: all final comparisons and tracking diagnostics.
- `adaptive.csv`: six controller outcomes, including full-space fallback.
- Per-molecule `result.json`: projection checks, spectra, full histories,
  controlled rotations and hashes of the executed production source.
- `tracking_guards.json`: cross-basis, missing-metric, unresolved-block and
  orbital-rotation diagnostics.
- `execution_provenance.json`: versions, native binary and raw reference hashes.
- Oracle driver: `tools/qualification/qualify_tda_projection_adaptive.py`.
- Tracking diagnostics: `tools/qualification/qualify_tda_tracking_guards.py`.
- Aggregation: `tools/qualification/summarize_tda_projection_adaptive.py` requires
  numerical-source hashes to match the current files before writing a summary.
