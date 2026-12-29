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

## Qualified molecular contact fields

Both final ten-retained/four-excluded fits passed the unchanged E/G gates,
physical Cartesian-force checks, rigid-motion covariance and composed-well
checks. Full coefficients, identities and all individual residuals are in
`indole_fit.json` / `pyridine_fit.json`; the corresponding `*_request.json`
files reproduce the fitting input through the registered owner.

| Dimer | Maximum excluded energy error / Eh | Maximum excluded scan-gradient error / Eh bohr^-1 | Cartesian FD error / Eh bohr^-1 |
| --- | ---: | ---: | ---: |
| Indole--water | 1.32932e-5 | 2.89322e-5 | 1.34849e-11 |
| Pyridine--water | 6.87402e-6 | 3.42485e-5 | 2.68761e-11 |

The radial minima are 2.09198935 angstrom, -5.00214646 kcal/mol (indole),
and 1.97018145 angstrom, -8.08399080 kcal/mol (pyridine). The unchanged
water reference fixes the energy multiplier to 1.4295895934.

## Explicitly authorized new pyridine MD

The user's subsequent instruction authorized four further replicas with the
qualified parameters. `pyridine_MD_plan.json` records that authorization,
the preserved original production checkpoints and the standard KeyMaker
protocol. `pyridine_MD_qualification.json` records all four passing actual
systems on Mac Studio, with the original 200-step NVE, CPU/MPS parity and
bitwise stochastic-restart gates. The isolated runtime uses source
`cba8df38`; installed shared packages and original trajectories are untouched.

The new phase-space states retain positions, velocities, angular momenta and
random-number streams from each completed original 200 ps run. Cached E/G
are cleared for the new Hamiltonian; the new local segment clock starts at
zero. Each replica has 100 ps re-equilibration and 100 ps production under
the unchanged 0.5 fs, 300 K protocol. Two bounded workers call the existing
KeyMaker launcher and qualified production handoff, with replicas 3 and 4
queued after 1 and 2. The runtime directory is
`/Users/vincenzobarone/Compute/pyridine-water-refined-md-20261229` on Mac Studio.
MD launch/qualification is not a statement that production is completed.
