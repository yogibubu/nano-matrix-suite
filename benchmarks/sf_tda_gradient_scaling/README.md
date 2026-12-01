# SF-TDA gradient scaling audit

This benchmark audits the matrix-free orbital-response part of the analytic
localized SF-TDA gradient at fixed local environment. One atom and one
orthogonal localized orbital are added at every step; only nearest-neighbour
orbital rotations are retained. Coefficients use column-compressed storage,
the root metric is pair-packed, and both AO--orbital transformations run in
the compiled kernel. Each size runs in a fresh process so peak resident memory
is comparable.

```console
python benchmarks/sf_tda_gradient_scaling/benchmark.py
python benchmarks/sf_tda_gradient_scaling/plot.py
```

The test records graph construction and adjoint wall times, maximum resident
memory, sparse working-set size, local rotation count, GMRES iterations and
residual. It deliberately reports the observed scaling without imposing a
timing pass threshold. Numerical correctness of the complete
analytic gradient is covered separately by the reconverged finite-difference
test in `tests/test_sf_tda_sparse.py`.

The current 64--8192 orbital run gives an end-to-end graph-plus-adjoint fit of
`N^0.961` and an asymptotic fit of `N^0.982`; the explicitly stored working set
scales as `N^1.001`.

This is an adjoint-scaling audit, not yet an end-to-end molecular timing.  In
particular, a linear rotation graph does not establish a linear gradient if
AO--MO transformations or metric workspaces remain quadratic.
