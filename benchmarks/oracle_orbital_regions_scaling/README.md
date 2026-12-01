# ORACLE orbital-region perception scaling

Measure ORACLE's geometry/topology pass and orbital-region construction on a
set of XYZ structures. Use nested systems from one structural family so that
composition and locality remain comparable. The benchmark reports repeated
resident-call medians, the screening backend, candidate-pair count, bonds,
regions, and effective exponents between adjacent sizes.

```bash
PYTHONPATH=packages/matrix-oracle/src:packages/matrix-chem/src \
python benchmarks/oracle_orbital_regions_scaling/benchmark.py \
  --repeats 5 --output results/oracle_regions.json structure_1.xyz structure_2.xyz
```

This measures perception only; it is not an electronic-structure timing.
Candidate-pair counts and exponents must be reported with timings. Timing
scaling alone can hide an accidental all-pairs allocation on a sparse input.
