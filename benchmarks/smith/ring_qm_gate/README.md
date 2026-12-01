# Minimal QM gate for ring landmarks

This benchmark tests whether the four symmetry-unique cyclohexane landmarks
used by the general SONIC ring-path construction are sufficiently stationary
at the definitive electronic-structure level to justify an MP2 Hessian.

The frozen first stage consists of exactly four canonical MP2/cc-pVTZ
energy-and-analytic-gradient calculations.  A Hessian is admitted only when
both the maximum Cartesian gradient is at most `3.0e-4 Eh/bohr` and its RMS is
at most `1.0e-4 Eh/bohr`.  A failed landmark is optimized before any Hessian is
requested; no grid of extra single points is introduced.

Generate the ORCA inputs with:

```bash
python benchmarks/smith/ring_qm_gate/prepare_inputs.py
```

The input geometries are the complete structures transcribed independently
from the published GIC supporting information under
`benchmarks/smith/ring_paths/cyclohexane_frisch/landmarks/`.
Input serialization and output normalization use the public MATRIX ORCA
adapter.  This is the same backend-neutral energy/gradient contract used by
the xTB adapter; program-specific syntax and parsing do not enter the
coordinate, path or stationarity-gate code.

## Completed gradient gate

All four ORCA jobs terminated normally.  Energies are vertical values at the
published landmark geometries:

| Landmark | Relative energy (kcal/mol) | Max gradient (Eh/bohr) | RMS gradient (Eh/bohr) | Gate |
| --- | ---: | ---: | ---: | --- |
| chair | 0.000 | 0.002825 | 0.001651 | optimize first |
| twist-boat | 6.223 | 0.002879 | 0.001665 | optimize first |
| boat | 7.696 | 0.003131 | 0.001703 | optimize first |
| half-chair | 12.468 | 0.003142 | 0.001733 | optimize first |

None passes the frozen stationarity limits, so no MP2 Hessian was requested.
The next stage is a symmetry/SONIC-constrained optimization of the four
landmarks, not additional vertical sampling.  Exact energies, checksums and
the adapter provenance are stored in `gradient_summary.json`.
