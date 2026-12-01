# CYPHER hardware and compilation assessment — 2026-08-03

## Result

CYPHER itself contains no C, C++, Fortran or Rust source. The six diagnostic
families and the eight follow-up extensions are NumPy/SciPy Python code, so
there is no CYPHER-specific native kernel to compile without changing the
algorithmic contract.

The heavy numerical primitives are already supplied by architecture-native
NumPy/SciPy wheels and their BLAS/LAPACK backends. Rebuilding CYPHER as a
machine-specific extension would add packaging and reproducibility risk without
an identified bottleneck. The streaming accumulator and bounded solvent
matching keep the main memory and combinatorial costs controlled in Python.

## Probed runtimes

| Host | OS / architecture | Python | NumPy | SciPy | Compiler |
| --- | --- | --- | --- | --- | --- |
| Local | macOS ARM64 | 3.13.11 | 2.3.5 | 1.17.1 | Apple Clang 21 |
| ORACLE | Linux x86_64 | 3.11.13 | 2.4.6 | 1.17.1 | GCC/G++ 8.5 |
| MAC-STUDIO | macOS ARM64 | 3.12.13 | 2.3.5 | 1.18.0 | Apple Clang 21 |

ORACLE reports 128 logical CPUs; MAC-STUDIO reports 32 CPUs and 512 GiB RAM.
The source-level CYPHER gate is therefore portable across all three targets.

## Decision

No new compiled CYPHER backend is justified at this stage. If profiling later
identifies solvent matching as a dominant cost, the first candidate is a small
architecture-local C++/Cython kernel for the Kabsch cost matrix. Such a kernel
must be built independently on ORACLE and MAC-STUDIO; no binary artifact may be
copied between x86_64 and ARM64.
