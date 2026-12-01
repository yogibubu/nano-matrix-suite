# ZAFF INTERPHASES benchmarks

This benchmark audits the exact planar Gaussian-erf image reaction field used
by INTERPHASES. Point-image electrostatics is never a permitted fallback.

It records:

- direct and automatic energy-gradient timings, including fallback telemetry;
- direct and requested-FMM Hessian-vector timings and exact-kernel parity;
- sequential versus multi-density batched HVP timings;
- persistent versus rebuilt charge-kernel products;
- independent versus vectorized geometry batches;
- direct/automatic numerical parity;
- direct/spectral HVP parity at the requested error tolerance;
- reciprocity, semidefiniteness and parallel-translation diagnostics;
- analytic gradient directional-derivative error;
- analytic Hessian-vector error against an independent gradient difference.

Run from the MATRIX checkout:

```bash
python benchmarks/zaff_interfacial_pcm/run_benchmarks.py \
  --output benchmarks/zaff_interfacial_pcm/results.json
```

The frozen penetration profile used in the SERAPH manuscript is reproduced by:

```bash
python benchmarks/zaff_interfacial_pcm/run_penetration_profile.py
```

It compares the Gaussian-erf and point-image energies for one unit charge
approaching a dielectric-12 interface and records the finite analytic contact
limit. The point curve is a comparison only and is never used by ZAFF.

Timings are descriptive. Correctness contracts live in
`tests/test_zaff_interfacial_pcm.py`.
