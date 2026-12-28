# Exact compiled exchange contraction

The existing `DFExchangeTensor` owns the fitted occupied/virtual MO tensors and
their content checks. Its reference NumPy contraction is retained. The optional
C++ kernel performs the same sum over every auxiliary function, distributing
independent auxiliary slices across the assigned OpenMP workers. Each worker
uses the existing SciPy BLAS GEMM with one BLAS thread. Bounded worker-local
buffers and a fixed reduction order replace repeated large transposes and
intermediate allocations. Real and imaginary response components are retained.

Reuse inspection found the shared `matrix_numerics.native` backend selector and
the existing SciPy BLAS interface. Both are reused. No BLAS implementation,
electronic parameter, auxiliary fitting, quadrature or response tolerance changes.
The measured native XC AO evaluation accounted for only 1.53% of the earlier
profile, so an additional AO-value cache was not introduced.

Build in the existing runtime, without dependency updates:

```sh
cd packages/matrix-pyscf
python setup.py build_ext --inplace
```

Linux builds use OpenMP; other platforms retain a serial build and the NumPy
fallback. `MATRIX_PYSCF_DF_CONTRACTION=auto` uses the compiled kernel for
substantial work when available; `python` selects the original contraction and
`compiled` selects the optional extension through the shared backend policy.
The automatic work threshold changes execution only. Compiled binaries and
build directories are not versioned.

## Frozen Ag control

`Ag-native-exchange.json` records the Oracle check on the qualified
pyridine–Ag20 band-12 negative displacement, with the original orbitals and
38.2 GB exact exchange cache. No SCF was run. Both implementations used the
same twelve-thread allocation and two real vectors representing one complex
response vector. The existing response was paused during the control and
resumed by an independent guardian, including on child-process failure.

| Contraction | Time (s) |
|---|---:|
| NumPy, first measurement | 56.045 |
| C++ | 18.428 |
| NumPy, repeated measurement | 52.554 |

The relative difference is 3.65e-16; the conservative exchange-kernel speedup
is 2.85. These timings do not establish an end-to-end response speedup.
Seven tiny compiled tests also check nonsymmetric tensor factors, complex
vectors, thread budgets, invalid layouts and the production cache selection.
Full six-component Ag/Au qualification of the separate recycled solver remains
in progress and is reported in `qualification.md`.
