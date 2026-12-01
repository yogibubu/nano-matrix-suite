# LINK large-molecule optimizer benchmark

This benchmark isolates optimizer-side dense linear algebra from electronic
structure and coordinate construction. It measures every coordinate dimension
in a fresh process and records the peak resident set size together with the
metric/Hessian component timings.

Run it from the repository environment:

```bash
python benchmarks/link/large_molecule_optimizer/benchmark_optimizer_kernels.py \
  --output benchmarks/link/large_molecule_optimizer/results/local-dense-baseline.json
```

The timings are report-only. Scientific acceptance tests compare energies,
Cartesian gradients, active rank, symmetry, descent, restart replay and worker
reproducibility; they do not use machine-independent wall-time thresholds.

Run the bounded-memory comparison with:

```bash
python benchmarks/link/large_molecule_optimizer/benchmark_lbfgs_kernels.py \
  --output benchmarks/link/large_molecule_optimizer/results/local-lbfgs.json
```

The L-BFGS benchmark records exact stored secant bytes, two-loop time and
fresh-process RSS for a fixed history length.

Run the complete sparse coordinate-pipeline benchmark with:

```bash
python benchmarks/link/large_molecule_optimizer/benchmark_sparse_coordinate_pipeline.py \
  --output benchmarks/link/large_molecule_optimizer/results/local-sparse-pipeline.json
```

This fresh-process profile follows bounded-degree synthetic chains from ORACLE
topology and local CSR primitives through SMITH's exact-rank sparse chart and
direct-sum certificate to LINK's nonmaterialized Cartesian map and metric
actions.  Calculator work is deliberately excluded and is not covered by the
reported scaling exponent.
