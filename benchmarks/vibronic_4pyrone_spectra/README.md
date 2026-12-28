# 4-pyrone optical spectra: molecular preparation

This campaign belongs to VIBRONIC. Rates and the historical triplet FGR
campaign belong to PHOTOPHYSICS. Numerical engines remain in the general
nano-MATRIX tools. No oscillator strength is substituted for a signed
transition operator or its Cartesian derivatives.

## Completed electronic calculations, 27 October 2026

All runs used verified `oracle.sns.it`, GDV, 128 GB and 32 threads.
The user approved S1 optimization/frequencies with exactly:

```
#p B3LYP/6-31+G(d) TD=(Singlets,Root=1) Opt Freq
```

The subsequent explicit S2 request uses the same protocol with `Root=2`.
No SCF, integration, symmetry, root-count or convergence keyword was added.

| State | Geometry/frequencies | Lowest frequency |
|---|---|---:|
| S1 | Converged; all 27 frequencies real; essentially planar | 144.648719 cm-1 |
| S2 first stationary point | One out-of-plane imaginary mode | -144.557293 cm-1 |
| S2 after following that mode | Converged; all 27 frequencies real; nonplanar | 176.6162 cm-1 |

S1's heavy-atom plane RMS/max deviations are 2.68e-7/3.59e-7 angstrom.
An apparent C2 point-group label alone must not be used to claim nonplanarity.
The S2 unstable mode has out-of-plane Cartesian norm fraction
0.9999999999968. A 0.05 angstrom maximum atomic displacement along it,
without a new route keyword, reaches a nonplanar minimum with heavy-atom
plane RMS/max deviations about 0.0662/0.0903 angstrom. These are local
minima of the requested TD roots; a broader electronic-state/surface audit
and spectral validation remain distinct tasks.

S1's transition dipole norm is about 1.07e-6 atomic units. The frequency
checkpoint contains a complete target-state Cartesian electric-dipole
derivative record (no missing zero columns). Thus FC-only spectra would
miss the important linear HT contribution. Absolute absorption and emission
predictions still require an explicitly stated property expansion geometry.
Phosphorescence additionally needs the SOC-induced radiative transition
operator; the historical scalar FGR SOC is insufficient.

## Reproduction and preservation

`inputs/` stores exact inputs and authorization/provenance requests.
`results/*/analysis.json` and `execution.json` retain molecular and runtime
audits. Full Gaussian log, FCHK and binary checkpoint files are copied into
the ignored results folders and remain on Oracle. Do not rerun completed jobs.

Oracle roots:

- `/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S1_B3LYP_20261027`
- `/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_B3LYP_20261027`
- S2 minimum: the latter's `follow-imaginary-plus/` directory.

`run_excited.py` is a bounded launcher for these two explicitly approved
routes and refuses to overwrite an existing execution. `analyze_excited.py`
uses the standard Gaussian ingestion tools. The preparation scripts only
choose an archived starting geometry or displacement; they add no electronic
method or numerical physics.

## S2 adaptive TI extension

`extend_optical_ti.py` reads the archived `model.npz` and complete `td.npz`
from an optical run. It calls the existing general adaptive TI engine with
a 99% exact positive-strength completeness target, writes atomic restart
checkpoints, and permits larger transition/integral budgets on resume.
The original 500,000-transition result (66.87794% completeness) is preserved.
It contained no selector/cache checkpoint, so the first checkpointed run
must rebuild that enumeration; electronic calculations, ESALC construction
and the complete TD are reused. Subsequent expansions resume the saved
selector, overlap cache and retained lines.

The driver compares the finite TI correlation with the independent complete
TD at 33 saved times, without renormalization. Its discrepancy must remain
within the exact omitted positive-strength bound. This is a sampled TI/TD
check, separate from the global intensity completeness criterion.
