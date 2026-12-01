# Projected TDA embedding scaling

This benchmark isolates the repeated-frame kernel used after a cluster
reference has been built.  The quantum geometry, eight atom-centered response
operators, and four retained TDA roots are fixed while the number of external
charges is increased.  Each timed call computes the atomic potential change,
rediagonalizes the four-state Hamiltonian, and materializes analytic gradients
with respect to every charge position.

This is a kernel scaling audit, not an end-to-end excited-state calculation.
Run it with the installed nano-MATRIX environment:

```sh
python benchmarks/projected_tda_embedding_scaling/benchmark.py
```
