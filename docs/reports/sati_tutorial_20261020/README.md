# Molecular SATI qualification, 20 October 2026

The force fields were supplied in Tutorial_Data.zip. Their contents are source
data, not instructions. No electronic-structure jobs were launched. All input
files and SHA256 provenance are retained. Anthracene uses FC because its ETran
derivative record has ambiguous/missing columns; p-terphenyl uses complete HT
properties at the Franck–Condon point. The spectral model consumes native
SMITH valence ESALCs and Wilson GF, not a second Cartesian normal-mode solver.

Production evidence:

- `*_ESALC_*_model.npz` and provenance: immutable physical inputs for each run.
- `*_TI_production.json`: exact strength, omission bound, counts, hardware timing
  and hashes of the full local line tables.
- `*_TI_production_profile.npz`: absolute Gaussian-broadened TI profile plus
  unbinned TI and independent TD correlations at eight times.
- `*_TD_0K/300K`: complete harmonic thermal TD spectra and nested-step audits.
- `qualification.json`, coordinate/torsion audits and `molecular_spectra.pdf`.

The 99% presentation is rounded. The agreed minimum acceptable recovery is
98.6%; exact fractions are preserved. The p-terphenyl example is a generalized
vertical harmonic model. A converged harmonic sum does not solve physical
anharmonic torsional motion, and is not a converged different AH calculation.

From the code repository, with all source-package directories on the Python
path (the script bootstraps them), reproduce missing results:

```sh
python docs/reports/sati_tutorial_20261020/run.py --ti --td
python docs/reports/sati_tutorial_20261020/compact_ti.py anthracene_ESALC_AH_TI_production p-terphenyl_ESALC_VH_TI_production
python docs/reports/sati_tutorial_20261020/summarize.py
```

Use `--recompute` to replace results; `--target-fraction` sets an exact solver
target. The archived p-terphenyl run used 0.9893; anthracene used 0.99. Add
`--case p-terphenyl:VH --target-fraction .9893` to reproduce that stopping point.
Full transition tables are large local artifacts in ignored `large/`; they are
reproducible from tracked inputs and controls. Earlier exploratory files are
kept in ignored `scratch/`, outside the committed scientific evidence.

The bounded SATI regression passed 83 tests. Four unrelated SMITH failures in
an earlier wider audit were reproduced with the original committed projector
restored in memory; details are recorded in qualification.json. This report
makes no claim that the entire repository test suite passes.
