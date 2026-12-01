# LOCK CH3SH RAM36 closure

## Scope

This report closes the five-step CH3SH differential work: preserve the
qualified state, reduce diagonalization cost, establish the valid basis
domain, localize the remaining residual, and decide whether another nonlinear
refinement is justified.

## Results

1. The previous complete qualification is preserved in commit `e3b86b139`.
2. Per-J state retention replaces the former maximum-J allocation. The
   controlled benchmark gives 1.34x for this change, 2.67x for parallel block
   solution, 1.99x for cached operator assembly, and 12.12x for compiled
   derivative kernels. All 10 performance and parity gates pass.
3. The Fourier basis changes the observed-family term values by at most
   `8.20e-7 MHz` between `k_max=18` and 20 through `J=61`. The 15-state
   torsional contraction is a fitted RAM36 model cutoff: 14 states shift the
   high-J spectrum by up to 87.9 MHz and 16 states expose spurious roots up to
   `8.77e5 MHz`. It is not a free convergence parameter.
4. The 23,310-frequency residual has RMS `0.117624 MHz`. The largest grouped
   RMS is `0.160387 MHz` for `J=30-39`; A symmetry gives `0.158288 MHz`, while
   E gives `0.079308 MHz`. Every isolated operator-order block predicts less
   than `1.4e-5 MHz` further local RMS reduction.
5. The final independent evaluation covers 27,279 components and 7,816 states
   through `J=61`. It passes all five scientific gates with unblended RMS
   values of `0.129001 MHz` (MW) and `0.125531 MHz` (FIR). Runtime is 59.25 s,
   down from 70.11 s for the previous complete evaluation. The projected gain
   from another nonlinear iteration is negligible, so no further fit was run.

## Evidence

- `docs/reports/lock_ch3sh_ram36_performance_20261016.json`
- `docs/reports/lock_ch3sh_ram36_basis_convergence_20261016.json`
- `docs/reports/lock_ch3sh_ram36_residual_diagnostics_20261016.json`
- `examples/lock/ch3sh_ram36_2019/fixed_parameter_refined_report.json`

The qualification establishes numerical agreement at the precision of the
public RAM36 frequency artifacts. It does not claim bitwise identity with the
original proprietary executable or a new fit to laboratory observations.
