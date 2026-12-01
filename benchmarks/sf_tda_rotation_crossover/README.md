# Local SF-TDA external-rotation crossover

This benchmark isolates the matrix-free external-orbital adjoint.  It compares
the complete canonical rotation space with a one-dimensional bounded rotation
graph and reports the certification cost separately.  It is a kernel crossover
measurement, not a substitute for molecular end-to-end qualification.

Run from the repository root with one native thread:

```bash
python benchmarks/sf_tda_rotation_crossover/benchmark.py
```

Production routing must use a separately qualified molecular campaign and may
select the local route only when its a posteriori error certificate passes.
