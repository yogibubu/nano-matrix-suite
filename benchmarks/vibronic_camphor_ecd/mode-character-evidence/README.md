# Physical interpretation of the assigned final-state camphor modes

The exact final ESALC-GF field and chart used for the production spectrum are
reconstructed from the existing Gaussian results. All 75 reconstructed
frequencies agree with the archived production ordering (maximum difference
0 cm^-1). Cartesian tangent vectors are obtained through the same Wilson
mass-metric right inverse; normalized mass-weighted vectors are orthonormal
to 5.6e-14. Atomic numbering is that of the archived geometry and XYZ files.

The assigned final modes are:

- v1, 118.108903 cm^-1: collective carbonyl/cage wag with gem-methyl torsion.
  The oxygen carries 38.18% of the normalized mass-weighted displacement;
  the two gem-methyl rigid-rotor directions account for squared overlaps
  totaling 15.90%.
- v2, 169.447285 cm^-1: coupled torsion of the two geminal methyl groups.
  The squared overlaps with localized C3-C9 and C3-C11 rigid-rotor directions
  total 68.97%; the remaining motion includes the carbonyl and cage.
- v9, 297.993159 cm^-1: cage/methylene deformation with methyl mixing.
  The C6H2 group (C6, H13, H15) carries 32.90% of the mass-weighted norm.
- v15, 513.253810 cm^-1: carbonyl bend/pyramidalization and cage-angle motion.
  Carbonyl C4 carries 20.67% of the norm. The leading normalized primitive
  projections are O1-C4-C2 bending and the U(4,2,7,1) out-of-plane coordinate.

Atomic percentages are squared mass-weighted displacement norms. Rotor
percentages are squared overlaps with unit mass-weighted localized rigid-rotor
directions. Primitive squared cosines are geometric diagnostics, not an
additive potential-energy distribution. result.json retains the supporting
scores, source FCHK/chart hashes and the complete bond graph; modes.npz retains
the geometry, masses and all modal vectors. mode-*.xyz files visualize each
selected eigenvector at explicitly arbitrary amplitudes. No scan, fit or new
electronic data is used.
