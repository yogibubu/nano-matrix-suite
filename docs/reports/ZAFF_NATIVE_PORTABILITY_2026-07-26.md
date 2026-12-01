# ZAFF native-kernel portability report

## Contract

The Python/NumPy implementation is the scientific reference. The optional
`matrix_zaff._zaff_native` extension implements three independent float64
paths:

1. energy only;
2. energy plus analytic Cartesian gradient;
3. analytic Cartesian Hessian-vector product.

`MATRIX_NUMERICAL_BACKEND=auto|python|compiled` selects the implementation.
Failure to import the extension falls back to Python unless strict mode is
explicitly enabled. Release builds target the NumPy 1.24 C API and do not use
`-march=native`.

## macOS ARM64 validation

Validated on 2026-07-26 with:

- macOS 26.5.2, ARM64;
- Python 3.13.11;
- NumPy 2.3.5 at runtime;
- Apple Clang 21.0;
- an isolated `cp313-cp313-macosx_12_0_arm64` wheel.

Python/native comparisons cover energy, gradient, a materialized symmetric
Hessian, Hessian-vector products, persistent Verlet-list accounting,
concurrent calls with the GIL released, automatic selection and strict or
non-strict fallback. Absolute and relative comparison tolerances are
`2e-13`, tightened to `2e-14` for Hessian symmetry.

The complete MATRIX regression with automatic native selection from two atoms
upward produced:

```text
1580 passed, 67 skipped, 8 known warnings
```

The median speedups for 384 atoms over seven repetitions were:

| Derivative tier | Python / compiled |
|---|---:|
| Energy | 325x |
| Energy + gradient | 390x |
| Hessian-vector product | 659x |

Even the two-atom benchmark was faster through the extension, by about 2x,
5x and 9x respectively. The automatic threshold is therefore two atoms but
remains configurable through `MATRIX_NATIVE_MIN_WORK`.

## Linux x86-64 gate

Run on ORACLE from a clean checkout:

```bash
python3 -m pip install --no-deps --no-build-isolation \
  -e packages/matrix-numerics -e packages/matrix-zaff
python3 -m pytest -q tests/test_matrix_zaff_native.py
python3 tools/benchmarks/benchmark_zaff_native.py --atoms 384 --repeats 7
```

Then run Ruff, the dependency and version gates, and the complete pytest
suite. Record CPU model, compiler, Python and NumPy versions, wheel tag,
parity results and architecture-local timings here. Linux validation remains
pending until ORACLE is available.
