# Sampled spectra, competing assignments and LOCK Studio review

These additions continue the existing `matrix lock assign` workflow. They use
native Fourier/DVR Hamiltonians, the coupled-F spin assembler and the shared
LOCK/MORPHEUS trust-region least-squares engine. No molecular correction or
reference-program frequency table enters these implementations.

## 1. Fit the measured spectrum

```sh
matrix lock profile-fit examples/lock/spectral_profile_review/profile.json \
  --surface docs/reports/lock_initial_assignment_20261020/surface.npz \
  --out build/profile_result.json
```

Input schema: `matrix.lock.spectral_profile_fit.v1`:

- `fit_request`: the existing `matrix.lock.lam_spectral_fit.v1` model,
  variables, QM predicates, optional correlated QM covariance, and explicit
  component selectors in `observations`. These selectors identify transitions;
  their peak-frequency values are not added to the channel objective.
  `lam_states` defaults to one, for both spin-free and coupled-F adapters.
  Basis qualification remains a separate scientific requirement.
- `profile.channels`: ordered, unique `id`, `frequency_MHz`, measured `signal`,
  positive signal `uncertainty`, and optional `role` (default `training`).
  Other roles are evaluated after fitting and never enter the objective.
- `profile.covariance` and optional `covariance_labels`: signal covariance,
  indexed by channel IDs. Training channels receive its marginal submatrix.
  Frequency-measurement covariance is rejected: it has different units.
- `profile.parameters`: `amplitude`, `gaussian_sigma_MHz`,
  `lorentz_hwhm_MHz`, `baseline`, `slope_per_MHz`, `frequency_offset_MHz`.
  Gaussian widths are standard deviations; Lorentzian widths are HWHM.
- `profile.instrument`: an optional fixed `gaussian_sigma_MHz`, convolved in
  quadrature, plus `offsets_MHz` and nonnegative `weights` for a measured or
  calculated instrumental response represented as discrete quadrature masses.
  The masses are normalized once; they are not interpreted as point samples
  of a density without quadrature weights.
- `variables`: nuisance variables with `profile.*` paths, initial values,
  scales, bounds and optional priors. These are fitted alongside native
  Hamiltonian variables. `max_nfev` is the explicit overall fit budget.

The model is a sum of unit-area Voigt components, with one signal amplitude
and a linear baseline over the recorded windows. Native E1 strengths and
thermal populations vary with the Hamiltonian and contribute analytic
intensity derivatives. `fit_request.profile_weight_mode="fixed"` uses the
explicit component weights instead. The reference intensity normalization
is fixed at the declared initial model and absorbed in the amplitude.
The instrumental convolution, line centers, widths and nuisance directions
all have analytic derivatives. The fit keeps the existing overlap guards,
QM penalties, covariance whitening, rank and stationarity checks.

Supply the complete transition list for each fitted window, including weak
or unassigned components that contribute signal. A preselected peak list
alone cannot establish completeness. Do not count the same raw channels and
centroids extracted from them as independent measurements. Correlations or
rank deficiency between amplitude, widths, baseline and Hamiltonian shifts
are diagnosed rather than resolved by silently fixing a physical parameter.
Line mixing, saturation, collision-induced coherence and derivative detection
are outside this isolated-line model.

### Variable projection (default)

Declared `profile.amplitude`, `profile.baseline` and `profile.slope_per_MHz`
variables are eliminated by a bounded linear least-squares solve at each
nonlinear point. Hamiltonian parameters, widths and frequency offsets remain
in the shared nonlinear trust-region solver. Fixed linear parameters stay
fixed; no additional nuisance variable is silently introduced. Set the request
field `"variable_projection": false` to compare against the joint fit.

Channel whitening and complete correlated QM penalty blocks precede the
elimination. Correlations between linear and nonlinear QM variables are kept,
without conditioning on or freezing the eliminated parameters. A column-scaled
SVD guards the linear rank; finite coefficient bounds use bounded least
squares. The analytic reduced Jacobian includes the residual-dependent term
and is exact within a fixed active set. At bound changes it is piecewise smooth.
Convergence is checked on the full augmented problem, including the eliminated
coefficients. A model with only linear variables needs no nonlinear iterations.

`fit.parameter_covariance` reports the full local joint covariance in original
parameter order, including linear/nonlinear cross terms, without residual-based
noise rescaling. It is not the conditional covariance obtained by treating the
linear solution as exact. Rank-deficient or bound-active solutions do not receive
Gaussian standard errors; the report states why the matrix is unavailable.
These are local model-conditional uncertainties, not a global accuracy guarantee.

The five-variable example reduces the nonlinear dimension from five to three.
A bounded same-machine comparison records equivalent predictions and joint
covariance, and a median timing improvement of about 1.24 over three warm
repeats. Both modes visit four distinct native Hamiltonian parameter points
in this example; it does not demonstrate fewer diagonalizations or a universal
speedup. Reproduce with:

```sh
python examples/lock/spectral_profile_review/compare_projection.py \
  --surface docs/reports/lock_initial_assignment_20261020/surface.npz \
  --out build/projection_comparison.json
```

Methodological reference: D. P. O'Leary and B. W. Rust, *Computational
Optimization and Applications* **54**, 579–593 (2013),
[doi:10.1007/s10589-012-9492-9](https://doi.org/10.1007/s10589-012-9492-9).
The LOCK extension keeps full channel and QM covariance blocks in the
augmented separable objective.

The supplied **noise-free synthetic** example uses five native transitions,
255 channels, two rotational shifts and three nuisance variables. Validation
channels have deliberately altered signals. It is a software consistency
example, not evidence of molecular prediction accuracy.

## 2. Compare complete assignment alternatives

```sh
matrix lock assign examples/lock/spectral_profile_review/alternatives.json \
  --surface docs/reports/lock_initial_assignment_20261020/surface.npz \
  --checkpoint build/alternative_maps.npz --out build/alternative_maps.json
```

An optional `alternatives` object activates bounded branching:

```json
{
  "maximum_hypotheses": 8,
  "maximum_nodes": 512,
  "maximum_total_evaluations": 120,
  "minimum_objective_gap": 9.0
}
```

All alternatives use the same retained measured peaks, uncertainties,
correlations, Hamiltonian, variable-release schedule and QM predicates.
They start from the same declared values. Choices are drawn from the
previously retained matching candidates, with one-to-one physical component
usage and the declared minimum family support. Combination differences
exclude inconsistent complete maps for independent frequency errors; with correlated
frequency errors, maps proceed to the full-covariance fit rather than being
rejected using a diagonal approximation. Blends are not fictitious energy edges.

The comparison score is the Gaussian data chi-square plus the unchanged QM
penalty. The gap is a declared discrimination rule, not a posterior
probability or a calibrated significance threshold. A null assignment,
search truncation, exhausted fit budget or unqualified fit prevents automatic
selection. The report retains every attempted map and its fit/blocked status.
It does not infer that an unfinished alternative is worse than a converged
one. A different number of measured rows is never rewarded by a lower score.

`selected_assignments` and `selected_refinement` are separate from the initial
matching report. They propose a discriminated map without rewriting the
initial hypotheses. Selection remains conditional on the catalogue and search
scope. Completed alternative fits are checkpointed and skipped on restart;
an unfinished fit restarts from its declared initial values. The single-map
`--stage-limit` interface does not apply to alternative comparison.

The synthetic example retains 30 initial accepted peaks and one ambiguous
peak with two physical candidates. One full map passes native refinement;
the other violates measured combination differences. This checks native
integration. A separate deterministic regression checks comparison of two
converged fits, retention of null alternatives, search truncation and replay.

## 3. Review in LOCK Studio

Open LOCK Studio from Keymaker and select **Assignment review**.

1. Load an assignment result and its configuration. Attach a profile result
   to inspect the measured and fitted channel signal rather than stick plots.
2. Select a peak to inspect candidate IDs, matching-cost differences and blend
   component counts. The plot highlights its measured frequency. The panel
   also shows fit residuals, competing fit objectives, initial/final parameters
   and marginal shifts from declared QM priors or predicates.
3. Choose a recorded candidate or leave the peak unassigned, providing a reason.
   Withheld peaks cannot be assigned through this interface. Reusing one
   physical transition for two measured peaks is rejected; release its old
   assignment first when revising a conflicting map.
4. **Save review and export** writes an atomic
   `matrix.lock.assignment_review.v1` artifact and a separate
   `matrix.lock.reviewed_assignments.v1` observation export under the project
   reports directory by default. Source hashes and hash-linked decision events
   preserve the original result and the decision history. Reloading a review
   verifies its content hash. Refit exported proposals using the normal
   covariance, cycle, overlap and convergence qualification.

The panel can submit assignment or sampled-profile configurations through the
normal MATRIX job queue. Fits do not execute on the GUI thread. A source
artifact is never overwritten by the run action. Marginal QM shifts shown in
this panel do not replace correlated identifiability or predicate-direction
diagnostics from the native fit.

## Reproduce both examples

With MATRIX installed or this checkout on `PYTHONPATH`:

```sh
python examples/lock/spectral_profile_review/run.py \
  --surface docs/reports/lock_initial_assignment_20261020/surface.npz \
  --out build/spectral_profile_review
```

Outputs include both numerical results, a restart checkpoint and a Studio
review artifact. No electronic-structure calculation, remote host or network
access is needed.
