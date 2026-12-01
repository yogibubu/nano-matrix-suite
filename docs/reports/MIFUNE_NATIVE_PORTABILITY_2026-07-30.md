# MIFUNE native-kernel portability report

## Scope

The optional `matrix_mifune._mifune_native` C++17 extension accelerates three
operations repeated throughout rigid and multiresolution simulation:

- reconstruction of atomic coordinates from rigid centers and quaternions;
- reduction of atomic gradients to body forces and space-frame torques;
- minimum solvent-center distance from an arbitrary set of solute sites.

All kernels use float64 arithmetic, release the Python GIL while computing,
and retain independently selectable NumPy reference paths. The build uses no
`-march=native`, OpenMP, or unsafe floating-point reassociation. Runtime
selection follows `MATRIX_NUMERICAL_BACKEND=auto|python|compiled`; a missing
optional extension falls back to the reference unless strict mode is
requested.

## Parity

`tests/test_matrix_mifune_native.py` compares compiled and reference
coordinates, forces, torques, and minimum distances. The focused MIFUNE suite
passed 40 tests on macOS ARM64. The same source compiled without modification
on Linux x86-64 with GCC 8.5 and reported the correct host architecture.

## Measured performance

The commissioning workload contained 1000 three-site rigid bodies. The
minimum-distance case used 1500 solvent centers and 400 solute sites. Values
below are milliseconds per call from the 2026-07-30 commissioning runs; they
are architecture-specific measurements, not portable performance guarantees.

| Kernel | macOS ARM64 Python | macOS ARM64 C++ | Speedup | Linux x86-64 Python | Linux x86-64 C++ | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| rigid coordinates | 6.439 | 0.0356 | 181x | 12.876 | 0.0686 | 188x |
| force/torque reduction | 0.541 | 0.0535 | 10.1x | 0.965 | 0.0860 | 11.2x |
| minimum site distance | 10.228 | 0.343 | 29.8x | 21.057 | 0.516 | 40.8x |

The macOS build used Clang 21.0 on Apple Silicon. The Linux build used GCC
8.5 on Oracle x86-64. Oracle lacked the system `python3-devel` header, so the
test build used the ABI-matched Python 3.11 header already present in an
isolated user environment; neither the running simulation environment nor
system packages were changed. The temporary build tree was removed after the
measurement.

## Reproduction

```console
python -m pip install -e packages/matrix-mifune --no-deps
python -m pytest -q tests/test_matrix_mifune_native.py
python tools/benchmarks/benchmark_mifune_native.py
```

Release qualification requires the parity test on every binary target.
Performance thresholds remain architecture-specific.
