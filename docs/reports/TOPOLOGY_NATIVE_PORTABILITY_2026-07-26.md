# Native graph and cycle perception portability report

## Scientific and execution contract

The reference path is the existing deterministic Python/NumPy implementation.
The optional `matrix_chem._chem_native` C++17 extension preserves its
continuous, geometry-first perception contract and returns the same canonical
chordless Horton minimum-cycle basis. No hard valence model is introduced.

The CPU extension fuses continuous coordination numbers, coordination-aware
Pyykkö radii, candidate connectivity, accepted bonds, and cycle perception for
systems up to the configured small-system boundary. The extension releases
the GIL during numerical and graph work.

For large systems the GPU is used only where its regular parallelism helps:
tiled geometric candidate screening. Apple MPS float32 results are an
over-inclusive envelope and undergo CPU float64 certification. CUDA may
screen in float64. Graph traversal and exact GF(2) basis selection remain on
the CPU. The Python path and spatial cell list are always available.

## macOS ARM64 validation

Validated on 2026-07-26 with Python 3.13.11 and Apple Clang 21.0. The extension
is compiled explicitly as C++17 without host-specific instruction flags.

Targeted parity covered continuous descriptors, accepted bonds, hydrogen
filtering, macrocycles, fused polycycles, spiro systems, ring-size limits,
excluded metal atoms, deterministic parallel calls, GPU screening provenance,
and CPU certification:

```text
47 passed, 1 skipped
```

The skipped test requires an optional Torch MPS/CUDA runtime, which is not
installed in the current Python 3.13 environment. The fallback path was
exercised; actual MPS execution remains a separate gate.

For a 432-atom, 822-edge synthetic grid the compiled exact cycle kernel was
6.6 times faster than Python. Complete coordinate-to-cycle timings were about
46 microseconds for 24-atom glucose and caffeine and 103 microseconds for
71-atom cholesterol. RDKit was roughly three to four times faster on these
small examples, but its connectivity plus SymmSSSR contract is not the same
as MATRIX continuous perception plus a deterministic chordless minimum-cycle
basis. Both timings are retained to prevent misleading claims.

An isolated `cp313-cp313-macosx_12_0_arm64` wheel was built and installed into
a temporary target. It contained the native extension, excluded the C++ source,
and reproduced the expected six-membered ring through the installed package.
The complete MATRIX regression after fusion produced:

```text
1578 passed, 74 skipped, 8 known warnings
```

## Remaining release gates

1. On ORACLE, build a clean Linux x86-64 wheel and repeat parity, concurrency,
   end-to-end benchmarks, and the complete suite.
2. On a machine with Torch CUDA, validate GPU screening and its crossover.
3. On a compatible macOS environment with Torch MPS, validate conservative
   screening and float64 CPU certification.
