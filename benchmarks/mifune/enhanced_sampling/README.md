# MIFUNE enhanced-sampling validation

`tools/audit/validate_enhanced_sampling.py` runs one deterministic contract on every
architecture:

- finite-difference audit of the implemented analytic umbrella plus
  metadynamics gradient;
- BAOAB sampling of a radial harmonic umbrella with a known
  three-dimensional canonical distribution;
- unbiased and well-tempered sampling of the same radial double well;
- bitwise comparison of uninterrupted and checkpoint/restart trajectories,
  including the complete hill history.

The short double-well trajectories demonstrate barrier acceleration and
restart integrity; they are not presented as converged free-energy
calculations.  Timings are recorded for regression detection, not as a ranking
of dissimilar hosts.

Run from an activated MATRIX source environment:

```console
python tools/audit/validate_enhanced_sampling.py --output validation.json
```

The disclosed records were generated on 2026-07-27 with the exact same
parameters and random seeds.
