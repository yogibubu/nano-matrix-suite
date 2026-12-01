# 2-thiouracil hydrate gas-phase MW search

This directory freezes the 2026-07-30 SENTINEL/CYPHER scan of
2-thiouracil·(H2O)n, n = 1–5, targeted at rotational spectroscopy.

## Protocol

- physical model: gas phase, with a distant ellipsoidal anti-dissociation wall;
- no CPCM, first-shell coverage objective, or solvent-chain constraint;
- exploration and local refinement: GFN-FF;
- soft Pareto coordinate: atomic plus ring-centred hydrogen-bond network;
- final pool: hybrid union of eight thermodynamic minima and up to twelve
  final energy/H-bond Pareto or motif-signature representatives;
- final feature values never contribute to the physical energy;
- incremental population inheritance between successive water counts.

The experimental monomer reference is C. Puzzarini et al.,
*Phys. Chem. Chem. Phys.* **15** (2013) 16965–16975,
DOI `10.1039/C3CP52347K`. It reports the isolated 2-thiouracil microwave
spectrum, not hydrate assignments.

## Production summary

| Waters | Wall time / s | Feasible archive | Retained minima | Maximum atomic H-bond score | Maximum ring H-bond score |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 132.93 | 14058 | 9 | 1.234 | 0.403 |
| 2 | 229.81 | 13549 | 13 | 2.171 | 0.549 |
| 3 | 265.06 | 13203 | 14 | 2.741 | 0.274 |
| 4 | 372.83 | 14008 | 13 | 4.510 | 0.513 |
| 5 | 472.96 | 12195 | 12 | 5.662 | 0.404 |

The sum of per-composition wall times is 1473.60 s; the measured whole-command
wall time is 1477.69 s. All 61 retained XYZ files preserve the rigid water
geometry, with O–H distances between 1.0117999999 and 1.0118000001 Å.

`2-thiouracil_gas_phase_composition_records.json` contains every retained
candidate's relative GFN-FF energy, atomic and ring-centred H-bond scores,
motif signature, rotational constants, and retention channels.
`sentinel_ga_results_gas_phase.json` is the compact run-level record.

These are search-level results. Relative energies and rotational constants
must be recomputed after a common higher-level Cartesian optimization before
experimental assignment. The compressed full GA archives remain reproducible
runtime artifacts and are intentionally not versioned.
