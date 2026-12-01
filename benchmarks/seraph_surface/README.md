# SERAPH finite-surface validation

Run from the MATRIX repository root:

```bash
python benchmarks/seraph_surface/run_validation.py
```

The benchmark freezes a four-layer finite silicon model, removes the inward
bulk, constructs the one-sided ZAFF interface, enumerates adsorption sites,
and generates a surface-diffusion path.  The gates verify:

- strict NPBC and one-sided explicit coordinates;
- exact preservation of retained source atoms;
- rigid-motion covariance of the cut and adsorption sites;
- C2 quintic diffusion interpolation with stationary endpoints;
- deterministic site generation and Gaussian-erf handoff declaration.

The benchmark validates construction contracts.  It does not report an
adsorption energy or diffusion barrier; those require a declared ZAFF or
electronic-structure model.
