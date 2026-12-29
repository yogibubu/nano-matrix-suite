# Water-referenced selected contact pairs

Canonical implementation: ARCHITECT (`water_pair_fit`, `water_pair_validation`),
ZAFF (`selected_pair` and the existing inverse-distance radial owner), and
MIFUNE (`fixed_solute_water`). KeyMaker route:
`water-referenced-pair-fit.v1`; the command-line equivalent is
`architect fit-water-pair request.json --output fit.json`.

The published water model, charges, mixing rules and unselected interactions
are unchanged. Only the declared original non-electrostatic cross pair is
subtracted and replaced. A virtual-site force is contracted back to physical
atoms. The fitting entry point reads saved records and never launches QM or MD.

## Reference and numerical checks

All numerical checks ran on Oracle (`oracle.sns.it`), in an isolated runtime at
`/local/scratch/home/enzo/water-referenced-contact-fit-20261229/stage`.
The laptop only edited and transferred sources and inspected results.

- `replay_verification.json`: successful OH + methanol reference, 226 retained
  and 42 excluded observations; the original 1e-4 E/G gates pass.
- `published_host_equivalence.json`: standard MIFUNE owners reproduce the
  unmodified published case owners exactly for total energy and physical
  gradients on both original nine-point dimer scans.
- `tests_pair_and_protocol.xml`: 18 passed tests (selected-pair fitting,
  physical forces, virtual sites, composed minima and KeyMaker registration).
- `tests_existing_radial_owners.xml`: 16 passed tests for the existing radial
  and conservative contact-response owners.
- `catalog_freeze.json`: frozen KeyMaker registration, with historical
  catalogs and protocol contents preserved.

Original four controls per solute remain excluded: H--acceptor radii 1.70,
2.00, 2.35 and 3.40 angstrom. Additional retained radii were explicitly
approved: 1.675, 1.925, 2.425, 3.85 and subsequently 1.7625 angstrom per
solute. No further quantum point is generated automatically.

The electronic model is H20/jun-cc-pVTZ, CP=2, with D3(BJ) added from saved
geometries, using the published PBE0 damping parameters explicitly for H20.
Gaussian native integrated forces are projected in the input Cartesian frame.
Checkpoints and running work are preserved remotely.

The fit records bind the selected parent and replacement to a parameter hash.
Electronic E/G qualification remains separate from physical Cartesian-force,
virtual-site and composed-minimum checks. This contact-channel qualification
does not launch or claim a new solvent production trajectory.
