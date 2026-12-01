# Apple FP32 ground-state measurements

The production calculator uses a GPU FP32 predictor followed by CPU FP64 SCF
certification and an analytic gradient. CPU remains the automatic default.

## FP64 refinement qualification

Automatic selection is implemented in `matrix_gfn2.refinement_policy` and
qualified by `m3_ultra_auto_refinement_qualification.json`. Four independently
persistent calculators use CPU, forced canonical, forced occupied, and
automatic refinement on the same displaced geometries. Qualification includes
three cyclically interleaved repetitions per size, convergence of all calls,
energy/gradient comparisons, and two short NVE checks. The automatic route
selects canonical refinement in both qualified cases; the CPU remains the
automatic device default. The decision and reason are recorded in every call.
The full library regression suite passes 211 tests; 31 tests pass on MAC-STUDIO.

The packaged calibration requires a 10% complete-call advantage at both
adjacent qualified sizes before selecting occupied refinement. Unqualified
hardware, versions, threads, numerical conditions, or sizes select canonical
without an online calibration cost. `MATRIX_GFN2_MPS_REFINE_OCCUPIED=0|1`
retains explicit overrides. Existing electronic and final canonical checks
are unchanged. The initial calibration uses the supplied conservative
complete-call comparison; the persistent four-route qualification independently
confirms the canonical choice without the fresh-context control's overhead.

`m3_ultra_fp64_refinement_qualification.json` qualifies FP64 density-seed
selection, transported orbital frames, and cached occupied-refinement blocks.
All three are implemented, with the original electronic thresholds and final
canonical certification retained. Maximum CPU/hybrid discrepancies are
1.410e-11 Eh and 4.601e-8 Eh/bohr. All recurrent predictors and both short NVE
checks pass; cold CPU retries remain explicitly recorded.

| AOs | CPU (ms) | Canonical control (ms) | Iterative hybrid (ms) |
|---:|---:|---:|---:|
| 384 | 77.11 | 102.89 | 106.02 |
| 1536 | 1734.13 | 2080.00 | 2400.03 |

The canonical control rebuilds its GPU context and disables occupied
refinement, while retaining the new density selection. On this hardware its
complete-call time is lower: no universal performance benefit is assigned to
orbital transport or iterative refinement. CPU remains faster than either
GPU route. `MATRIX_GFN2_MPS_REFINE_OCCUPIED=0` selects canonical refinement.

Independent profiles (`ground_state_profile_fp64_refinement.json`) give
105.47 and 2407.83 ms, versus 123.46 and 2877.02 ms in the corresponding
pre-refinement profile below. This measures the combined change. At 384 AOs,
disabling density selection, orbital transport, or block reuse separately
gives 121.15, 110.61, and 106.89 ms (`ground_state_no_selection.json`,
`ground_state_no_transport.json`, `ground_state_no_blocks.json`). The last
difference is small and does not establish a timing advantage. Each profile
records source hashes and enabled options.

Selected warm host restarts require two SCF cycles. At 384 AOs the transported
frame reduces canonical solves from two to one. At 1536 AOs conservative
checks still require two despite successful metric transport; transport does
not guarantee elimination of the first eigensolve. Validation: 195 local
regression tests and 15 tests on MAC-STUDIO pass. No production checkout on
MAC-STUDIO was modified.

## Operator and overlap optimization qualification

`m3_ultra_ground_state_qualification.json` contains three interleaved,
synchronized complete calls per route on Apple M3 Ultra, with one CPU thread,
300 K electronic occupations, energy target 1e-10 Eh and mixer target 1e-8.
The geometries are displaced between calls. The fresh-context control uses
the same exact-zero compression and Cholesky transform as the persistent
route, but canonical diagonalization throughout its FP64 refinement.

| AOs | CPU (ms) | Fresh GPU/CPU (ms) | Persistent GPU/CPU (ms) |
|---:|---:|---:|---:|
| 384 | 77.06 | 129.23 | 121.02 |
| 1536 | 1728.70 | 2835.12 | 2784.46 |

All recurrent GPU predictors are accepted. Cold tiopronin and the 96-AO
cluster require the documented CPU retry. Maximum CPU/hybrid discrepancies
over the completed cold and recurrent cases are 1.024e-11 Eh in energy and
4.872e-8 Eh/bohr in Cartesian gradient. Both short water NVE comparisons
pass (1.2 fs, steps of 0.1 and 0.05 fs). These are short consistency checks,
not a qualification of long-time dynamics. No complete-call crossover is
observed in the 6--1536 AO range.

An additional 2304-AO cluster was attempted but interrupted while its cold
CPU reference was still in SCF/DIIS. It consumed one CPU core and approximately
3--4 GB physical memory, rather than exhausting the M3 Ultra resources.
Its timing and numerical accuracy are unqualified; no speedup is reported.
The completed smaller cases were retained using `qualify.py --resume`, which
validates recorded source hashes, native binaries, hardware and thresholds
before reusing measurements.

## Isolated profiling comparison

`ground_state_profile_before.json`, `ground_state_profile_exact_support.json`,
and `ground_state_profile_final.json` separate the original predictor,
exact-zero endpoint compression, and compression plus Cholesky metric.
All use the same displaced geometries, three interleaved repetitions, and
one host thread. Diagnostic Python profiles are separate from timed calls.
Their medians are not pooled with the three-route qualification above.

| AOs | Original hybrid (ms) | Exact support (ms) | Final hybrid (ms) | Final CPU (ms) |
|---:|---:|---:|---:|---:|
| 384 | 156.77 | 131.18 | 123.46 | 77.14 |
| 1536 | 3327.11 | 3031.44 | 2877.02 | 1724.99 |

The complete hybrid call decreases by 21.2% and 13.5%, respectively. At
1536 AOs the final host SCF/refinement still takes approximately 1.82 s,
versus 0.94 s for the CPU route. GPU iteration time is approximately 0.06 s.
The next limiting work is therefore host refinement and its canonical
certification, rather than the GPU SP2 products. The CPU post-SCF phase,
including the gradient, costs approximately 0.49 s on either route. Phase
timers are nested: the gradient time must not be added again to post-SCF.

The exact-support optimization retains pairs where any prepared overlap,
dipole, second moment or core-Hamiltonian entry is nonzero. There is no new
cutoff. At 1536 AOs, 293681 of 1180416 pairs are retained and recurrent
upload volume falls from 183875584 to 91655144 bytes. The Cholesky transform
satisfies X^T S X = I and uses existing LAPACK factorizations and triangular
solves. General congruences replace the symmetric-transform assumption;
the final finite-temperature FP64 certificate is unchanged.

Reproduce the bounded profile with:

```sh
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python benchmarks/gfn2_mps/profile_ground_state.py \
  --waters 64 256 --repeats 3 --output profile.json
```

Measurements were made in an isolated MAC-STUDIO temporary snapshot, without
modifying its production checkout. No GPU advantage or larger-system
qualification is inferred from these data.
