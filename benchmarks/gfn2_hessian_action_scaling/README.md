# GFN2 analytic Hessian-action scaling

The benchmark times one complete analytic ground-state Hessian--vector product
after the converged orbital state and the reusable response context have been
built.  Separated methane replicas retain the long-range SCC interaction while
keeping a fixed local chemical environment.  It measures the production
matrix-free operation used by iterative vibrational solvers; it does not time
the explicitly quadratic materialization of every Cartesian column.

```sh
python benchmarks/gfn2_hessian_action_scaling/benchmark.py
```
