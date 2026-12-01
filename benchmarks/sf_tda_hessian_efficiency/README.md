# SF-TDA analytic Hessian efficiency

This benchmark times the matrix-free analytic second-derivative layer while
keeping the two scaling variables separate.  The first audit increases the
nuclear dimension at fixed localized selected space.  The second fixes the
nuclear dimension and increases the selected TDA space.  Each audit records
one gradient, one analytic Hessian action, and the projected complete-Hessian
cost of `2 D` gradients for a central difference, where
`D = 3 N_atom - 6`.  A third audit times the complete analytic Hessian call
directly; its wall time is not reconstructed by multiplying an action by `D`.
The electronic audit also compares the named per-contribution reference path
with the production fused traversal for AO, SCC/multipolar, embedding, and
orbital-adjoint directional kernels.
The same differentiable Hamiltonian is used throughout, and the
finite-difference and reciprocity residuals are retained in the JSON result.
The nuclear scaling exponent is the robust Theil--Sen log--log slope over the
five largest dimensions, which prevents one cache-transition timing from
dominating the reported asymptote.
The analytic response uses the production shifted-diagonal right
preconditioner and deflates up to 16 already converged TDA roots; every result
is certified against the original undeflated response equation.

Run from the nano-MATRIX repository root after installing `matrix-gfn2`:

```sh
python benchmarks/sf_tda_hessian_efficiency/benchmark.py
```

This is an operator-efficiency and derivative-algebra benchmark.  Molecular
accuracy and the cost of rebuilding displaced ground states are qualified by
separate tests.
