# Thermal Gaussian correlations with symmetric resolvents

The C++ harmonic executor uses this exact algebra for thermally populated
Gaussian traces. It applies to both dipole correlations and general Hermitian
operator banks (including signed and complex operators). Prepared-input formats,
physical frequencies, displacements, populations and optical operators do not
change. The zero-temperature reduced trace and small systems keep their existing
execution route. No population threshold or mode truncation is introduced.

## Common Gaussian factor

The existing overlap preparation forms the positive matrix

    A = Omega_i + J^T Omega_f J
    L = [ sqrt(2 Omega_i), J^T sqrt(2 Omega_f) ].

Its Hermite quadratic matrix satisfies M = L^T A^-1 L - I. Cholesky whitening
W = chol(A)^-1 L therefore gives M = W^T W - I and W W^T = 2 I. The rank of
M + I is the number n of molecular modes, even when the thermal trace has d=2n
active generating variables. The factor is prepared once, using the same
Cholesky factor and existing BLAS/LAPACK dependency.

## Two exact resolvents

For z containing the thermal populations and phases, let E=diag(sqrt(z)) and
S=E M E. Then P=diag(z) M = E S E^-1. Instead of forming P^2:

    (I-P^2)^-1 (I+P) diag(z) r = E (I-S)^-1 E r
    (I-P^2)^-1 diag(z) = E [(I-S)^-1+(I+S)^-1] E / 2.

The two generating-function means coincide. The determinant factors into
I-S and I+S. These are complex symmetric, so the executor uses pivoted LDL^T
factorization and symmetric solves rather than general complex LU plus a
matrix square. The factorization and solve are standard LAPACK ZSYTRF/ZSYTRS;
see [the LAPACK documentation](https://netlib.org/lapack/explore-html/d8/d0e/group__hetrf_ga27fd46a3155659145509e18074cf1851.html).

## Rank-n reduction

Writing U=W E and sigma=+1 or -1,

    I+sigma S = D_sigma + sigma U^T U,
    D_sigma = I-sigma diag(z),
    C_sigma = I + sigma U D_sigma^-1 U^T.

Woodbury solves and the determinant lemma reduce each factorization from d to n.
The implementation uses weighted W columns and existing complex BLAS products.
It does not form E^-1, avoiding division by tiny thermal populations. Near a
zero of a D diagonal (modulus below 1e-3), it reconstructs the full symmetric
resolvents. This is a solver-conditioning crossover, not a physical cutoff.
The reduction is enabled for n>=8 with more than n active thermal variables.

## Analytic determinant branch

M is real symmetric and orthogonal, and contraction by populations below unity
makes ||S||<1 for the stable, positive-frequency input domain. Hence I+/-S have
positive-definite real part. Their pivoted LDL^T Schur blocks retain that
property. For a scalar block Re(D)>0; a 2x2 block has eigenvalues in the right
half-plane and its determinant stays off the negative real axis. Summing the
principal logarithms of the blocks gives the analytic **unwrapped** determinant
logarithm. The sum is not folded back into (-pi,pi).

The reduced C factors are also accretive. Splitting W into initial and final
columns and using |z_f|=1 gives

    Re(C_sigma) = W_i diag[(1-|z_i|^2)/(2 |1-sigma z_i|^2)] W_i^T > 0.

Zero-population omitted initial columns contribute their limiting coefficient
1/2 in this identity. At a diagonal pole the full symmetric route avoids this
reduction. Nonpositive numerical Schur blocks or a failed factorization return
to the original LU/eigenvalue route. Thus the method also covers cases outside
the earlier global LU-phase bound, without diagonalizing the contraction matrix
at every time point. The legacy certificate field remains in diagnostics for
compatibility; new counters report reduced, full-symmetric and legacy evaluations.

## Qualification

`tests/test_vibronic_native.py` checks nonorthogonal mode maps, absorption and
emission, signed/complex operators, temperatures 0/298.15/30000 K, and grids
passing through diagonal poles. The existing shared-library preparation tests
also pass. The focused selection comprises 36 tests on Oracle.

`benchmarks/vibronic_orca_esd/profile_native_stages.py` interleaves executors,
records physical-input and executable hashes, preserves repeated outputs, and
accepts explicit nonnegative comparison tolerances. Its default remains exact
numerical comparison. `prepare_operator_case.py` reuses a complete physical
prepared model through the existing general operator exporter.

One-thread Oracle/EPYC measurements use the same prepared model in each pair:

| Model | Repeats | Correlation before / after (s) | Whole process before / after (s) |
|---|---:|---:|---:|
| 4-pyrone, 27 modes, 298.15 K | 9 | 0.404977 / 0.293375 | 0.467471 / 0.355116 |
| p-terphenyl, 90 modes, 298.15 K | 3 | 29.928869 / 1.926462 | 29.951272 / 1.950893 |

The correlation speed factors are 1.38 and 15.54; whole-process factors are 1.32
and 15.35. Maximum peak-normalized correlation differences are 2.03e-14 and
7.10e-14; spectral differences are 9.44e-16 and 1.01e-14. Zero-temperature
4-pyrone outputs remain byte-identical. No FFT algorithm or broadening model is
changed. Unrounded measurements, source/build provenance and representative raw
outputs are retained with the benchmark report.
