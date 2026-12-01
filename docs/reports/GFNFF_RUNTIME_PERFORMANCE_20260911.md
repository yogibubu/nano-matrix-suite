# GFN-FF resident runtime: reduced evaluation overhead

## Scope and implementation

This change accelerates the complete internal calculator
`matrix_zaff.GFNFFDynamicsRuntime`, also used by `GFNFFSession` and the
compiled GFN-FF branch of `ZaffBackend`. Optimization variables remain
SYCART. Energies, Cartesian gradients, force-field parameters, cutoffs,
EEQ convergence thresholds and analytic primitive curvatures retain their
previous definitions.

* The native dynamic Gaussian-bond kernel now returns its coordination
  state together with energy and gradient. Bonded terms, EEQ and D3 consume
  the same CN values; EEQ and D3 reuse the radial derivatives and pair
  directions. The Angstrom-to-bohr conversion is applied explicitly to
  the CN derivative buffers. There is no dense CN Jacobian.
* Bond, EEQ and D3 parameter models persist until their active pair lists
  change. Repulsion likewise retains prepared pair coefficients. Cutoff
  crossings invalidate these caches even when the Verlet skin is still
  valid. CN, charges and all geometry-dependent damping are recalculated.
* D3 reference tables are assigned in vectorized groups of element pairs,
  replacing the Python loop over every spatial pair. Both atom orderings
  retain the correct C6-table orientation.
* The non-linear-reference angle kernel operates directly on the cosine
  from scalar products. Removing `acos` followed by `cos` also makes that
  branch regular at collinear geometries. The separate theta-based
  linear-reference potential and its existing singularity policy remain.
* Gradient-only bond evaluations avoid direction/HVP scratch allocations.
  The total gradient is accumulated without stacking six full gradients.
* Each EEQ solve reuses fragment counts and its diagonal preconditioner
  across PCG iterations. It still solves the charges at every geometry;
  this change does not freeze the charges or loosen convergence.

`GFNFFDynamicsRuntime(model, profile=True)` adds `component_seconds` to the
execution metadata. Normal runs do not make timing calls. Parameter rebuild
counts, CN evaluation count, EEQ iteration count and EEQ residual are also
reported. The NumPy bond fallback shares the EEQ/D3 CN calculation and
retains its independent consistency check.

Rebuild `matrix-zaff` after updating the C++ source, using the project's
normal build/install procedure. The source-tree validation build used:

```sh
cd packages/matrix-zaff
python setup.py build_ext --inplace
```

## Validation

Baseline source: `d5222a5d320a7b180572350ffe12b1a12ebc7f32`.

The final Oracle build passed 43 tests covering complete/termwise libxtb
fixtures, independent component assembly on changing geometries, native
and NumPy paths, cache invalidation at cutoffs, analytic gradients/HVPs,
H/X-bonds, special torsions and initial GFN-FF curvature rules. An additional
25 selected local tests passed for SYCART, torsional curvature and native
kernel compatibility. Ruff and whitespace checks passed for the changes.

Existing tests for negative atomic EEQ hardness, positive full diagonal,
multiple torsions and theta-space curvature of linear-reference angles
continue to pass. The new cosine-angle tests cover exactly collinear and
nearly collinear geometries with directional finite-difference checks of
both the gradient and HVP.

## Oracle measurements

Host `oracle.example.invalid`, Linux x86-64, Python 3.11.15, GCC 8.5; one thread,
including both loaded OpenBLAS libraries. Baseline and changed C++ sources
were built independently in isolated scratch directories. The production
checkout on Oracle was not replaced.

Each value below is the median of 15 resident **energy-plus-gradient
evaluations** after warm-up. Every evaluation uses a slightly perturbed
geometry, including cutoff crossings; these are not repeated reads of a
cached result. The first row is the libxtb water fixture. Larger rows are
synthetic replicas of its typed kernels with nonbonded/EEQ coupling, not
chemically complete water-cluster parameterizations: no new inter-water
H-bond terms are inferred.

| Atoms | Baseline (ms) | Updated (ms) | Speedup |
|---:|---:|---:|---:|
| 3 | 1.047 | 0.448 | 2.34x |
| 24 | 2.678 | 1.217 | 2.20x |
| 96 | 16.747 | 8.919 | 1.88x |
| 384 | 317.298 | 204.654 | 1.55x |

Across all sampled geometries, the largest difference from the baseline
was `2.85e-14 Eh` in total energy and `3.06e-16 Eh/bohr` in a gradient
component. The 384-atom workload uses the FMM EEQ backend; smaller workloads
use the existing direct backend policy. EEQ is the main remaining cost in
the 384-atom profile. These measurements establish a reduced prefactor for
these workloads, not a new proof of end-to-end linear scaling or a reduction
in optimizer iterations.

Reproducible benchmark driver:
`tools/benchmarks/benchmark_gfnff_runtime.py`. It supports a complete compiled
GFN-FF model (`--model`) plus its geometry (`--xyz`), as well as the fixture
workloads used above. Select each revision's package using `PYTHONPATH` and
set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`; the script
also applies a one-thread runtime limiter. Raw measurements and gradient
samples are retained on Oracle under
`/example/compute-workspace/fast_scratch/gfnff-runtime-mSwEKu/{baseline,current}-final.json`.

## Integration boundary

LINK's `backend=gfnff` now constructs `NativeGFNFFSession` and executes
these internal kernels, both for scan points and resident optimization.
Supply `QMScanBackend(name="gfnff", force_field=Path("complete-model.json"),
processors=1)`. The file must be a complete ARCHITECT GFN-FF model or an
artifact containing it in `metadata.diagonal_seed_model`; atom ordering
and total charge must match the requested system. This interface does not
yet infer a complete GFN-FF model from arbitrary XYZ input.

The old libxtb adapter is available **only** as `backend=gfnff_reference`.
A missing native model is an error, never an automatic libxtb fallback.
Likewise a missing ZAFF library match no longer silently launches xTB or
libxtb: the user must supply a model or explicitly choose a different method.

The native initial-Hessian/SYCART provider uses analytic local curvatures
from the compiled GFN-FF terms, without gradient evaluations or a Cartesian
Hessian. Proper and special torsional contributions are summed by central
bond before applying the positive model-curvature floor; LINK must not
multiply the explicit outer-atom multiplicity a second time. Bond and
angle reference curvatures retain the previous model convention (undamped
reference curvature, not the complete instantaneous potential Hessian).
EEQ charges are recomputed at every geometry but exported by the session
only at its first evaluation.

Regression tests cover native/reference dispatch, missing-model rejection,
total E/G parity, first-point charge export, analytic reference curvatures,
and summation of nine torsions plus a special torsion. No full molecular
optimization campaign or periodic qualification was run as part of these
kernel benchmarks; the timings above are not total optimization times.

The focused integration suite passes 120 tests (five unrelated optional
calculator tests deselected), plus six targeted native-route/library tests.
The broader local run also exposed two unchanged ARCHITECT failures:
`test_link_optimize_gf_uses_zaff_hessian_for_frequencies` supplies raw Cartesian
optimization variables, and the quartic fit in
`test_zaff_anharmonic_acquisition_recovers_diagonal_derivatives_and_round_trips`
misses its tolerance. Both failures were reproduced with LINK and ARCHITECT
restored from the baseline in an isolated directory. Two other tests require
OpenMM, absent in this local environment. No tolerances were relaxed.

The same snapshot includes the concurrent LINK/MOLPRO composite restart
changes at the user's request. Existing composite/parser tests pass.
The composite-method task subsequently qualified H2CO CCSD/cc-pVDZ on Oracle:
the displaced-point outputs confirm reuse of CCSD amplitudes (record 4000.2)
and molecular orbitals (record 2100.2). Its follow-up fix uses the absolute
per-point `molpro.wfu` path, avoiding Molpro's global WFU-directory resolution
of relative names. This is one qualified CCSD case, not a blanket assertion
for every composite backend.
