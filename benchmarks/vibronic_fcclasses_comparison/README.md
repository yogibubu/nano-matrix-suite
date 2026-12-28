# Executed FCclasses3 comparisons

Run numerical work only on verified `oracle.sns.it`. The scripts consume saved
models/checkpoints; none acquires an electronic point. FCclasses3 3.0.4 is installed
at `/home/enzo/software/fcclasses3-3.0.4-installed/bin/fcclasses3`.

## Installation provenance

The official distribution website timed out. A public source mirror supplied
`fcclasses3-3.0.4.tar.gz` (URL and SHA-256 in `provenance.json`). This is a pinned
mirror acquisition, without an upstream signature. The archive carries GPLv3.
GNU Fortran 8.5.0 and the system OpenBLAS were used. Configure with a user-local
library directory exposing `liblapack.so` and `libblas.so` as symlinks to
`/lib64/libopenblas.so.0`, then build serially (`make -j1`; parallel module
compilation failed). No third-party source modification was needed.

Installed executable SHA-256:
`17b0f963227dbee1775bc1097060b1335ed28c9d640c6fe2bd06d77807b99fbb`.

## Scientific and timing controls

- `prepare_comparison.py` exports the supplied S1/S2 27-mode AH models and the
  original water Cartesian AH model. The general adapter is
  `matrix_trinity.fcclasses_export.export_fcclasses_harmonic`. It preserves
  frequencies, the nonorthogonal map, displacement, gap and real dipole/gradient.
- `compare_completed.py` compares absolute FC/FC+HT absorption profiles, using
  matched TD sample counts and step. FCclasses diagnostic `corr.dat` precedes
  its final spectral normalization and is not used as a normalized-correlation
  acceptance criterion. Exported spectra need no fitted scale or energy shift.
- `benchmark_water.py` measures three separate processes per program/method.
  User-approved FCclasses settings are `BOLZTHR=1e-12`, `CLASSIC=NO`. Existing
  approved l718 routes are reused unchanged. `--optimized-native` preserves
  older timing records and measures the final small-system implementation.
- `summarize_water_timing.py` reports full TI strength, finite output-window
  strength, profile errors, grids, process wall/CPU and native internal timings.
  TD has no finite-transition recovery percentage; its analytic manifold and
  finite-grid error are distinguished. Rounded l718 100.00% is not exact unity.
- `benchmark_fcclasses_ti.py` evaluates three finite per-class budgets through
  C7 on S2. Native `benchmark_native_ti.py` uses the existing adaptive C2 tree,
  four workers, and resumed 100k/1M/5M transition checkpoints. Budgets and classes
  differ; compare cost versus recovered **exact common positive operator sum**,
  not per-integral speed or a fabricated equal-completeness speedup.

Shared-server timings are observations, not exclusive-host scaling benchmarks.
The archived 50M native result recovers 91.37%; this campaign does not extend it.

## Small-system optimization

Small complete TI enumerations reuse `PackedHermiteCache` from adaptive TI,
eliminating Python dependency construction. Small TD contractions automatically
use 256-point blocks, bounded by the existing memory limit; explicit block
settings are preserved. Lightweight worker dispatch and deferred GF/QM imports
reduce prepared-model startup. The operator, state ordering, budgets, thermal
weights and exact sum rule are unchanged. Six Oracle regression tests compare
the old recurrence and explicit TD blocks, complex FC/HT/momentum insertions,
the cache failure boundary and lazy GF exports. Results and raw inputs are in
`docs/reports/fcclasses_matched_20261029/`.

## General standalone C++ backend

`matrix_trinity.vibronic_native` provides explicit C++17 build, physical-input
and execution APIs. `build_native_harmonic_runner` builds the standalone binary
and its typed shared-kernel library; compiler/library flags are configurable.
Build metadata hashes every packaged source and both binaries. No compilation
runs at import or first use. PocketFFT (BSD) and Faddeeva (MIT) have pinned
provenance and licenses in the package.

The public harmonic TI, TD, arbitrary-time correlation, operator-bank,
ECD/CPL/MCD/TPA/TPCD, KHD Raman and harmonic rate APIs accept `backend='cpp'`
and `native_executable=...`. Native adaptive TI shares the existing checkpoint
schema, integrity checks, positive-strength stopping and explicit budgets.
Checkpoints migrate in both directions without restarting completed work.
The overlap-grid and VPT2 transition-contraction APIs accept the same controls.
Coordinate construction, field/wavefunction preparation and JSON result
assembly stay with their existing owners. See `native-capability-audit.md` for
the precise functionality inventory and external qualification boundaries.

`benchmark_standalone.py` measures whole-process water runs and optionally the
FFTW-enabled FCclasses3 executable; `--grain-cm 5` matches the 2501-point output
size. `benchmark_large_native.py` uses the same general executable on the full
27-mode S1/S2 FC+HT models. `benchmark_native_ti.py` measures bounded C++
adaptive TI with resumed checkpoints, recording preparation, selection,
checkpoint and compressed-line export costs together. No benchmark launches
new electronic jobs. All benchmark scripts verify Oracle's identity.

The 77-test native suite covers dynamic dimensions, complex Q/P operators,
signed tensor forms, thermal emission, Voigt profiles, both determinant
branches, all Raman combinations, public radiative/nonradiative rates,
checkpoint migration, variational overlap grids and VPT2 order contractions.
The combined harmonic, optical, Raman, rate, VPT2 and variational integration
run passes all 153 tests (`test-native-integration.txt`).
Set `MATRIX_VIBRONIC_EXECUTABLE` to the explicitly built compute-host binary.
The tests never compile or choose a backend implicitly.

The TD determinant uses an exact branch certificate. For the thermally
weighted real symmetric Gaussian matrix C, Schatten Holder bounds the
analytic logarithm by -sum(log(1-s(C)^2)). A bound strictly below pi certifies
the principal LU determinant at every time; otherwise the spectral logarithm
is evaluated. Dense products use BLAS. Raman TD uses an analytic partial
Gaussian trace with complex external-state Hermite coefficients and exact
carrier integration of cubic interpolants. Electronic surfaces and resonant/
antiresonant pathways are combined coherently before rotational averaging.

Final evidence: `native-water-buffered-fftw.json`,
`native-27mode-buffered-fullgrid.json`, `fftw-build-provenance.json`,
`test-native-final.txt`. Timings include physical Gaussian preparation
and spectral export. Equal full 32769-point time intervals are used in the
27-mode comparison. Converged damped-window padding is qualified separately.
These measured cases do not imply universal speed or complete FCclasses GUI,
classical-sampling or pre-excitation workflow parity.

## Fused TI, block storage and explicit preparation reuse

The adaptive dipole/FGR batch crosses into C++ once for conditional selection,
packed Hermite recurrence, complex amplitudes, populations, energies and class
reductions. `diagnostics['timing_seconds']` separates preparation, selection,
recurrence, amplitudes/reductions, line management, checkpoint and final columns.

Checkpoints stream logical array blocks directly into ordinary, non-pickle NPZ
members. Their v1 schema, C-order integrity digest and atomic replacement remain
compatible with archived checkpoints. Both dipole and signed-bank checkpoint
owners avoid whole-table concatenation when saving. For bounded line memory,
pass `line_format='columns', line_storage_path=...` to adaptive TI: batches
append to disk and the returned columns are read-only NumPy memmaps. The default
in-memory and record interfaces remain available. Finite TI also supports
`line_format='columns'` to avoid building per-transition Python dictionaries.

`save_vibronic_columns(path, columns, compression_level=...)` writes standard
NPZ with bounded buffers, including strided memmap views. Levels 0, 1 and 6 are
lossless; 0 trades disk space for minimum export time. No float is quantized.
On the fixed 27-mode S2 campaign up to five million transitions, cumulative
calculation plus exports take 61.9 s at level 6, 45.7 s at level 1 and 35.4 s
without compression. Final archives occupy 294, 304 and 590 MB, respectively.
All recover the same 81.6559% positive strength sum, not a new convergence claim.
Single shared-server observations include all resumed stages and checkpoints.

`NativePreparationCache` is an explicit user-owned, bounded LRU; pass it as
`preparation_cache=...` to the public C++ dipole TI/TD/correlation routes and
rate controls. It reuses physical Gaussian preparation across changed operator
coefficients; finite overlap indices/values require the same state grid and
active insertions. TD correlations additionally key the complete operator and
time grid, allowing new widths without recomputing dynamics. Keys hash array
contents, temperature, origin, direction and binary identity; exact equality is
required. Requests sharing a context serialize on its reentrant lock. Cached
arrays are immutable, and published TD arrays do not alias private cache data.
Defaults retain at most 128 MiB / 32 entries; over-budget results are not retained.

The qualified 27-mode repeated requests take 11--13 ms in column TI versus
20--22 ms without reuse, and 6--8 ms in TD versus about 700 ms. Initial cache
fills cost 54 ms (TI) and 717 ms (TD) and are reported separately. These are
same-grid repeated requests, not cold-process comparisons with FCclasses3.
171 integration tests pass on Oracle. Archived v1 restart is additionally
verified from one million to 1,000,001 transitions without altering the source.
Evidence is in `docs/reports/vibronic_ti_pipeline_20261030/`.

## Matched complete-manifold TD and minimum-recovery TI controls

`benchmark_matched_model.py` accepts any saved real `wi/wf/J/shift/gap/mu/gradient`
model, uses the existing general IMPLICIT exporter, and compares cold standalone
processes with FCclasses3. Three runs alternate program order. Both use one BLAS
thread, the same physical operator and broadening, the same time interval and
spacing, and the complete harmonic manifold. `--reference-spectrum` also matches the
exported number of points to an existing FCclasses grid. FCclasses writes
its full one-sided diagnostic FFT interval, which extends beyond the native
Nyquist interval; the native output keeps the requested physical comparison
window. Profile residuals use their common window, with no endpoint
extrapolation. Only the reference point count is used to prepare native
input, never intensities. `--refine` halves the native time
step at fixed interval. Numerical setup, spectral contraction and export are
inside each timed process; electronic work, installation and compilation are
outside. The imported field may originate from a vertical model: its effective
two-quadratic-surface operator is exported unchanged, without acquiring a new
adiabatic field. Physical inputs, executable hashes, profiles, per-process
records and the refinement discrepancy are retained. Finished processes are
reused only when the input/executable/control identity matches.

`benchmark_matched_ti.py` compares cold adaptive-native and fixed-budget
FCclasses3 processes at a declared minimum **exact positive-strength recovery**.
The qualified S2 control uses a 54% threshold and the already exercised
FCclasses class budget of 10 million. Both must exceed the same minimum; their
actual batch/class overshoots are reported rather than treated as identical
transition sets. Every process includes setup, assignment export and a Gaussian
profile; native Python startup and its final checkpoint are also included.
One BLAS/recurrence thread is used. No extrapolation to 99% and no claim of equal
individual-line accuracy follows from this finite threshold control. This
benchmark uses the existing adaptive selector, storage and checkpoint APIs;
its profile conversion follows the established water benchmark.
