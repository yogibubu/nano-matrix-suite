# Coherent potential scaling for a native GVPT2 fit

## Parametrization

In a fixed mass-normal coordinate frame of the ESALC-I chart, let
s_i = exp(theta_i) and K_ii = s_i^2. Every potential derivative of order p is
multiplied by the product of its p coordinate factors. Thus

    omega_i' = s_i omega_i
    K_iij = s_i^2 s_j = K_ii sqrt(K_jj)
    K_ijk = s_i s_j s_k
    K_iijj = s_i^2 s_j^2.

No cubic force constant is fitted independently. Every acquired cubic remains
in the model. Geometric metric derivatives and the scalar density correction
are unchanged in the native chart. Property surfaces are not fitted by this
energy fit.

The rule scales the potential, rather than relabelling the coordinates. With
the oscillator lengths recomputed at the new frequencies, dimensionless
potential coefficients acquire one sqrt(s_i) per index. Dimensionless kinetic
coefficients acquire sqrt(s_i) for each momentum index and 1/sqrt(s_i) for each
coordinate index. `ScaledGVPT2Evaluator.native_field` exports the corresponding
native potential tensors so that production calculations use the same model.

## Fast operator evaluation

`matrix_trinity.scaled_field_fit.ScaledGVPT2Evaluator` precontracts the ladder
factors on a supplied fixed set of harmonic products. Cubic contributions
reaching the same virtual state are summed coherently before contraction.
Numba parallel kernels evaluate the cubic elements and the second-order
intermediate-state sums. Quartic matrix elements are stored as a sparse linear
combination of scaling monomials. Frequencies, denominators, GDV resonance
selection and the GDV closed-form DD overrides are recomputed at every point.
No force-constant magnitude truncation is introduced by this precontraction.

Exact character selection is used only when all modal symmetry actions are
diagonal. Other representations retain the full basis; scaling must commute
with all symmetry actions, preserving nonabelian multiplets. No molecular
point group or named molecular mode is assumed by the evaluator.

A fixed support accelerates fitting; it does not establish support convergence
away from the original field. Export the fitted field and qualify it using
the production solver and the same convergence tolerances.

## Fitting and assignment

`benchmarks/gvpt2_rates/fit_scaled_composite.py` reads observations as linear
combinations of level energies. A fundamental occurs once in the data vector;
several spacings referring to that fundamental do not duplicate it. Diagonal
weights and a full covariance use the shared `matrix_numerics` whitening and
SVD covariance routines, also used by the other nano-MATRIX fitting tools.

Spectroscopic product labels are assigned one-to-one by their harmonic-product
character within the available symmetry sectors. Keeping an energy rank fixed
can exchange the character of a label at an avoided crossing and thereby fit
the wrong observable. The fit uses both the QM start and a start informed by
the cold-band residuals; no line is removed or given an empirical correction.
Root-assignment stability under the Jacobian step is reported.

The optimizer uses positive log scales, explicit bounds, a central-difference
Jacobian, and a trust-region least-squares solve. The report includes SVD rank,
parameter covariance/correlation, active bounds, a half-step Jacobian check,
resonance-policy changes and every residual. AICc compares stages with the same
data and weights; the residual-variance parameter is counted when that variance
is estimated. A parameter count is not increased solely to lower the RMS.

When experimental errors are unavailable, unit weights are labelled working
weights and the covariance is scaled by residual variance. These are conditional
local uncertainties under the selected physical and assignment model; they do
not certify experimental measurement errors or predictive accuracy on unseen
molecules.

## Conditional labels in strongly mixed polyads

`fit_conditional_assignments.py` keeps the independent scale count fixed and
compares a bounded set of root assignments when a product label is distributed
across several eigenstates. Explicit common settings identify appreciable
candidates by their parent weight; they do not alter any force constant.
The alternatives are fitted separately. Well-characterized labels continue to
use a one-to-one character assignment in their symmetry sector; only the
ambiguous labels are conditioned on a particular spectral branch.

The Jacobian uses Hellmann--Feynman derivatives of the selected eigenvalues,
with central differences of the matrix. The matrix step is reduced if the
resonance-policy signature changes, rather than differentiating across that
switch. Parameter covariance is conditional on the chosen assignment.
Alternative assignments and their residuals remain in the report; a fit does
not independently establish an experimental assignment through intensities.

The exported field and selected columns are checked by
`qualify_scaled_fit.py` against the independent native assembler, including
mode permutation and phase changes. Production support refinement then starts
from those columns, reusing the acquired products and an on-disk checkpoint.
The original QM field remains the reference for the fitted parameters.

## Continuing on the acquired support

After production support refinement, `continue_scaled_fit.py` transports the
qualified target columns back to the original QM modal frame, checks every
native matrix block and prepares a new evaluator on the acquired products.
The fitted log scales supply the initial point; the independent parameter list
is unchanged. Explicit `--conditional-target-index` values preserve only the
ambiguous assignments. Other target labels retain their one-to-one character
assignment, avoiding accidental character exchange when a weak level crosses.
The helper currently requires diagonal molecular character actions and rejects
other representations explicitly.

`check_scaled_fit_continuation.py` reconstructs the penultimate acquired support
from the saved expansion ledger and compares both nested supports at the final
parameters. It also checks the Jacobian at half step, the resonance-policy
signature and agreement with the saved predictions. The report distinguishes
the external-state qualification at the parent fit from the nested-support
check at the final fit; the latter does not repeat external-state enumeration.
