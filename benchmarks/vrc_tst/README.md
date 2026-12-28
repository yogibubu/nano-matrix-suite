# VRC-TST molecular and operator checks

Numerical execution is restricted to Oracle or Mac Studio by the project
compute policy. Drivers verify the compute host. The installed general command
is `matrix-vrc-tst request.json result.json` (or
`python -m matrix_kinetics.vrc_cli request.json result.json`).

## Completed workflow

1. `qualify_rigid_water.py`: automatic ORACLE/SMITH contact, Gaussian water
   reference and Exp-PE representation, independent angular quadrature.
2. `qualify_oh_methanol.py`: two automatic exposed contacts on the published
   OH/methanol source surface.
3. `fit_methanol_interfragment.py`: finite energy-only charge-free fit with
   symmetry groups supplied by ORACLE; reuse observations with `--observations`.
4. `qualify_interfragment_fit.py`: fresh, independent angular flux comparison.
5. `qualify_resolved_methanol.py`: E,total-J minimization and independent
   production, including the exact separated-reactant limit.
6. `reassemble_methanol_statistics.py`: preserve the original unsummed rotor
   labels and reuse cached vibrational/DVR spectra. No new electronic point,
   Hessian, DVR acquisition or diagonalization is performed.
7. `couple_methanol_network.py`: both abstraction channels, shared capture and
   reverse flux, common rovibronic origin, existing Ar collision model.
   Zero angular transfer uses the exact independent-J solver. A declared
   nonzero `--angular-fraction` uses the full E,J operator as a sensitivity test.
8. `qualify_molecular_exploration.py`: existing GA/MC and analytic-force rigid
   MD on the same potential; includes restart.
9. `qualify_quantum_channels.py`: independent scalar and coupled-continuum
   checks of tunneling, reflection, and quantum thermal integration.

The archived molecular inputs belong to the existing OH/methanol project.
Required locations are explicit command arguments (`--molecular`, `--tight`,
`--coordinates`, `--reference-request`, `--capture`, `--statistics`, `--output`).
The source library must be built for the target host. It is not a QM backend
or a newly fitted electronic surface. Outputs preserve the frozen source and
coordinate hashes. Completed observations and state inventories are reused.

See `docs/reports/vrc_completion_20261106/` for qualified numerical summaries.
The manuscript is in `Documents/git/manuscripts/VRC_TST/` on the author's host;
this is separate from the submitted ARCHITECT paper.

## Source adapter and driver imports

The molecular drivers reuse the existing energy-only source adapter in
`benchmarks/clary_tunneling/qualify_oh_ch3oh_stationary.py`. They do not run its
stationary-point search. From the repository root, make the two driver
directories importable before calling a benchmark:

```sh
export PYTHONPATH="$PWD/benchmarks/clary_tunneling:$PWD/benchmarks/vrc_tst:$PYTHONPATH"
```

The public `matrix-vrc-tst` portable example does not require that adapter or
the external source library; it evaluates the already fitted field directly.
