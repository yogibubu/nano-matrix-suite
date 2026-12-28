# Native vibronic spectral acceleration

This is a numerical execution protocol for an already identified finite
Hamiltonian. It changes no electronic input, frozen field, occupation cutoff,
quadrature rule, physical coupling or convergence budget.

## 1. Identify reusable inputs

Verify the frozen Hamiltonian/field identities and acquisition-cache metadata.
Retain the original quadrature residual and parent matrix. Completed qualified
spectra can supply warm vectors and independent counts, provided their exact
finite-Hamiltonian fingerprints and array checksums agree. A source calculation
on a smaller basis supplies guesses only, never a count for the enlarged basis.

## 2. Plan and count the required energy windows

For every batch of spectator targets, form supports with radius
`sigma * sqrt(2 * max(0, log(2 * Gaussian_peak / tolerance)))` and merge only
overlapping supports. `plan_gaussian_energy_windows` implements this step.
Each acquired interval requires an independent count from unperturbed numerical
inertia or an already qualified complete spectrum of the same target matrix.
`SpectralWindowCount` records the interval, counts and matrix identity. Numerical
inertia is not a rigorous interval-arithmetic proof. Counting itself can remain
expensive; do not exclude that cost from complete-control timings.

## 3. Refine and qualify a recycled subspace

Use `load_recycled_guesses` to verify stored arrays without loading the obsolete
source matrix, and `embed_recycled_vectors` to map exact occupation labels into
the enlarged basis. Add guesses from the newly admitted blocks.
`refine_inverse_window` reuses one midpoint shifted factor for block inverse
iteration with the recycled vectors and guards. Wanted levels are selected as
extremal Ritz values of the inverse operator, then refined against the complete
physical operator; this avoids ordinary interior-Ritz spectral pollution. It accepts
`DenseShiftedInverse` (CPU float64/complex128 LU). LU does not supply inertia:
the independent count is still required. Factorization cost must be reported.
Inverse-image blocks use CholeskyQR2 with a full Gram check; a failed check or
factorization falls back to Householder orthogonalization. No spectral count,
physical coupling or final tolerance is changed by this choice.
The assessed Davidson variants did not qualify on the acquired enlargement and
are retained only as rejected experiments in the report, outside the tool API.

Iteration, workspace and optional elapsed-time limits are explicit. Failure,
stagnation, unresolved edges, or a count mismatch produces no accepted spectrum.
The reliable full-spectrum backend remains available. A residual alone never
establishes window completeness.

## 4. Choose the Hamiltonian action by measured cost

Available representations are the existing dense/sparse operator and
`NativeTensorQuadratureOperator`. The latter embeds packets in the full modal
tensor, transforms to the original quadrature grid, multiplies every residual
value, transforms back, and retains the declared basis. The factory
`native_extension_tensor_operator` preserves the frozen parent matrix exactly
and adds the same acquired extension residual. It requires no dense enlarged
Hamiltonian, SVD truncation, coupling pruning or additional PES evaluations.

`MetalCompensatedProducts` is an explicit optional backend. Two float32 words,
FMA product errors and compensated accumulation retain more information than a
single float32 word. This is not native IEEE float64. Modal tables, residuals
and intermediate tensors stay on Metal across transforms. Only initial packets
and retained final coefficients cross the device boundary. Importing the tool
does not import torch or initialize a GPU.

Full CPU comparison is the backend's default verification policy. Sampled
product comparison is only a diagnostic, not a bound on unsampled entries.
Approximate iteration must always supply an independent CPU qualification
operator. Compare cold and warm execution separately and measure the actual
batch width: a GPU is not automatically faster for every shape.

## 5. Preserve acceptance and Gaussian error control

Check every eigenpair residual in CPU float64/complex128 (`<= 1e-6 cm^-1`), the
entire orthogonality Gram matrix (`<= 1e-8`), the independent interval count,
and separation of every boundary from the retained levels (`> 10 * residual`).
`PreparedEnergyWindows` also checks cross-window orthogonality.

For each target, the distance to the complement of its covered interval bounds
the omitted Gaussian contribution by the full packet norm times
`Gaussian_peak * exp(-distance**2 / (2*sigma**2))`. Half the per-strength budget
is reserved for omitted bands and half for retained Gaussian-tail pruning.
Targets outside the covered windows are not accepted; the existing bounded
Chebyshev fallback remains active. These filter bounds, as in the existing CPU
backend, do not include eigenpair approximation, floating-point roundoff or
basis/domain errors; eigenpair residuals and orthogonality are checked separately.

`save_prepared_energy_windows` stores immutable arrays, checksums and count
provenance. Loading checks identities/checksums and repeats CPU residual and
cross-window Gram qualification.

## 6. Report the complete cost

Record loading/hash checks, counting, initial setup, refinement, final
qualification, window storage, sampling and publication separately and together.
The requested 60-second target concerns a new complete control. A fast matrix
product, a resumed calculation, or a small window alone does not satisfy it.
Basis, quadrature, domain, hierarchy and statistical convergence remain separate.

## 7. Contract Gaussian blocks before expanding initial-state rows

When the existing Gaussian generator has independent components, embed every
initial-state coefficient in the tensor of component occupation indices.
Contract each component overlap matrix into that tensor, ordering contractions
to limit the live intermediate size, and gather retained final rows only after
the contractions. Multiply the vacuum normalization exactly once. The harmonic
reference is the product of component vacuum columns. Preserve the existing
Gaussian threshold and all coefficient values, including complex coefficients.

The general kernel uses a 256 MiB temporary tensor guard and falls back to the
original overlap-matrix contraction when necessary. Shared paired-observable
packets use this same contraction. Validate packets and actual scalar
observables against the original path before production use. Report packet
contraction timings separately from model loading and complete controls.

Freeze common scalar-cache entries before a new independent validation and
sum this finite support deterministically through the existing residual sampler.
Keep the physical proposal/domain, error budgets and stopping rules unchanged.
Never substitute selected cached sums for the full rate or treat unresolved
residual uncertainty as zero.
