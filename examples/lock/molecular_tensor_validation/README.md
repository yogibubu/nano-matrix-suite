# Molecular qualification and consolidation

This validation uses frozen molecular data and the production solvers. Its
conclusions separate code behavior, numerical convergence and physical model
adequacy. No fitted molecular correction or new operator was introduced.

## Reproduction

Install the repository packages with the compiled LOCK extension. From the
repository root, in the source environment, run:

```sh
python examples/lock/molecular_tensor_validation/tensors.py --out build/molecular_tensors.json
python examples/lock/molecular_tensor_validation/refine.py --out build/molecular_refinement.json
```

The consolidation report records the complete regression command, scientific
package versions, native extension hashes and input/source identities. To use
all source packages without changing the installed checkout, set `PYTHONPATH`
to the absolute `packages/*/src` directories, joined by the platform path
separator, as recorded in the regression environment.

## Actual molecular tensor contraction

`tensor_inputs.json` captures the required existing B3LYP displacement
geometries, masses, one-mode potentials and frequencies for DCOOH--HCOOH. It
retains hashes of the three original source files. Displacement geometries
are retained only for the bounded component, while every potential is kept
for the confinement audit. Generated benchmark directories are not needed to
repeat the calculation.

SMITH mass-Eckart alignment gives one common body frame. The existing inertia
routine gives the inverse-inertia rotational tensor at every displaced
geometry. A fourth-degree coordinate expansion is contracted using the GF
one-mode solver (the exact one-mode limit of VSCF) and the production LOCK
property averager. The original nonuniform path images are retained; this
pointwise validation introduces neither an artificial active coordinate nor
an artificial path DVR.

For supplied mode 2, the 20-to-24-quanta tensor change is **1.112e-7 MHz**.
The largest property-polynomial sampling error is **5.113e-5 MHz** and the
largest vibrational averaging correction is **6.122 MHz**. This qualifies
modal-basis convergence of that pointwise rotational contraction, not the
complete vibrational, path-grid or electronic model.

The supplied fourth-degree potentials of modes **17 and 10** have negative
leading coefficients at some path images. Including the harmonic reference
does not make these quartics confining. Along the corresponding coordinate
axis, a variational ground-state limit is therefore unavailable. The complete
supplied n-mode model is explicitly **not qualified**. A finite answer from a
chosen truncated oscillator basis would not repair this defect. No clipping,
empirical stabilization or removal of the bad images is applied.

Dipole, spin and full kinetic tensor contractions remain covered by the
analytic regressions; no missing molecular property data are fabricated.

## Blind molecular fit and QM-correlation sensitivity

The 2-methylfuran calculation reuses the seven-parameter Hamiltonian, bounds,
primary-source input identities and frozen **34 training / 19 validation**
partition. It resumes each scenario from the same accepted fit. The original
QM inputs predict RMS residuals of **291.901 MHz** on training and
**259.882 MHz** on validation.

The same theoretical information is included once through seven correlated
predicates; duplicate parameter priors are removed from these comparison
requests. Correlations are explicit sensitivity hypotheses: 0.5 among ABC
fractional errors and 0.5 between the two Fourier coefficients. There is **no
measured QC covariance** in these inputs. The exercise must not be described
as calibration of QM uncertainty.

| Predicates | Training RMS / MHz | Validation RMS / MHz |
|---|---:|---:|
| diagonal | 6.788819 | 5.528766 |
| correlated | 6.788819 | 5.528494 |
| correlated_half_width | 6.788819 | 5.528188 |
| correlated_double_width | 6.788819 | 5.528577 |

All four fits pass the bounded statistical stationarity check. F remains at
its lower scale bound (0.8), and V6 at its upper scale bound (10). The validation
RMS changes by less than 0.001 MHz when correlations and widths are varied.
The remaining 5.53 MHz residual is therefore a model-adequacy issue in this
reduced example, not evidence that these predicate choices explain the error.
No Hamiltonian term, bound or predicate is tuned using validation residuals.
This is not a reassessment of a larger LOCK/BELGI parameter model.

For the correlated case, physical QM-to-refined values are:

| Parameter | Unit | QM | Refined |
|---|---|---:|---:|
| A | MHz | 8871.678 | 8787.9173 |
| B | MHz | 3548.74 | 3542.3689 |
| C | MHz | 2575.2 | 2564.9443 |
| F | MHz | 170257 | 136205.6 |
| rho_a | dimensionless | 0.054732262 | 0.064594962 |
| V3 | cm-1 | 376.12 | 334.63875 |
| V6 | cm-1 | -1.49 | -14.9 |

The JSON report also retains full parameter correlation matrices, predicate
pulls, formal uncertainties and residual groups by J, torsional state,
symmetry and training/validation role. Formal standard errors are conditional
on the model and cannot be read as achieved physical accuracy here.

## General selector correction

The molecular run exposed an input-path defect: symbolic Ka/Kc selectors had
no numeric index when the continuation subspace was built. In overlap tracking,
LOCK now resolves every selector on the initial eigensystem and follows that
eigenvector identity. The original public labels remain attached. Explicit
indices preserve their existing behavior and label tracking retains its own
semantics. Regressions compare symbolic and indexed fits and fixed-model
predictions; no molecule name enters the correction.

## Scientific boundary after consolidation

Code regression and these diagnostic runs can be frozen reproducibly. The
following physical claims remain unsupported by the available inputs:

- complete n-mode convergence for the supplied formic-acid-dimer quartics;
- calibrated correlated QM uncertainty from an actual QC covariance;
- experimental-uncertainty accuracy of the reduced seven-parameter
  2-methylfuran model.

Closing those claims requires a confining, independently validated PES
representation and independently justified QM error information. They are not
obtained by extending a finite-basis run or adjusting predicates to residuals.

## Sampled potentials and bounded adaptive acquisition

The alternative finite-support producer is `matrix_gf.solve_tabulated_pair_vscf`.
It builds sine DVR kinetic matrices and reuses the production pair VSCF solver.
Potentials, pure pair increments and tensor properties are evaluated only
inside their measured supports. Independent mesh, domain, density-tail and
self-consistency checks are recorded separately. Averaging the complete
kinetic quadratic form still precedes its rotational reconstruction.

`plan_tabulated_refinement` selects complete refinements under a hard sample
budget. It uses domain changes, density near boundaries, and density-weighted
differences between cubic and shape-preserving interpolation. The latter is
an acquisition indicator, **not an uncertainty bound**. Optional supplied
observable sensitivity weights can guide priorities; without such derivatives
the planner reports local unit weights and makes no splitting-error claim.
Families take turns so that one mode family cannot consume the pilot budget.
No empirical confining terms, clipping or extrapolated tails are introduced.

For each selected chart, the default proposal contains three larger nested
domain endpoints on each side and two interior midpoint probes. Existing
geometries and energies remain intact. The Cartesian chart must pass an affine
consistency check. The union of sample coordinates is not interpreted as a
fully populated Cartesian product across all charts.

```sh
python examples/lock/molecular_tensor_validation/qualify_domains.py \
  --plan SOURCE/sampling_plan.json --energies SOURCE/energies.json \
  --out SOURCE/domain_qualification.json
python examples/lock/molecular_tensor_validation/plan_adaptive.py \
  --plan SOURCE/sampling_plan.json --energies SOURCE/energies.json \
  --qualification SOURCE/domain_qualification.json \
  --out BATCH1 --batch-points 48 --total-budget 120
```

The campaign manifest stores cumulative allocated samples and attempted chart
identities. A resumed planner subtracts that allocation and rejects an increased
campaign budget. A chart already attempted in this campaign is deferred from
further automatic expansion. Source hashes must match the qualification report.
The separate GDV runner requires `--max-new-points`; it checks the number of
missing unique geometries **before submitting any job**. This limit counts
attempted geometries, including failures. Rigid-motion-equivalent geometries
can reuse a scalar energy; no permutation symmetry is presumed. Calculators
and checkpoints live in an external scratch directory, not another checkout.
Failed points are retained as failures and are not automatically retried.

The proposal size is configurable: `--domain-factors 2 --shape-points 0`
creates a sparse outer survey with two new samples per selected cut, rather
than filling every intermediate knot. Numerical wall positions can be probed
inside the measured hull with `qualify_domains.py --domain-probe-fractions`;
this tests wall convergence **conditional on the interpolant**, not its data
accuracy. Sparse surveys do not bypass interpolation validation.

An explicit SCF recovery uses a fresh scratch directory and consumes a new
budget allocation, including retries and known-energy controls. `--scf-intrep`
preserves B3LYP/def2TZVP, D3(BJ), the UltraFine integration grid and convergence
exponent 8. The complete electronic model is specified explicitly and checked
before submitting jobs. `--cold-start` prevents a density checkpoint being
passed between different geometries; `--point-timeout` bounds each attempt.
The independent controls compare scalar energies without fitting a scale or
offset. If any control is missing or differs by more than the declared
consistency tolerance, the next planning cycle produces an explicit stop report
and **no executable acquisition manifest**. It does not spend the remaining
budget on additional domain points. An existing output directory cannot be
overwritten by a later decision.

These safeguards bound computational expenditure; they do not guarantee
qualification within the budget. Unsampled cuts, pair surfaces with insufficient
support, unresolved interpolation sensitivity, and uncalibrated QC covariance
remain explicit scientific limitations. Passing analytic and regression tests
does not remove them.
