# Unitary normal form for signed local quartic fields

## Why the earlier completion needed correction

A negative quartic derivative is valid local Taylor data. Diagonalizing a
polynomial `H0 + modified V3 + V4` globally changes a local perturbative
expansion into a variational PES. If that polynomial is unbounded below, large
oscillator bases introduce spurious low levels. Refusing all negative quartics
would therefore exclude valid perturbative inputs instead of fixing the
formulation. No artificial sextic, clipped coefficient or selected-state
frequency correction is introduced here.

The default is now `formulation="normal_form"`. The earlier direct quartic
matrix remains `formulation="quartic_variational"` for explicit comparisons.
Only that variational comparison requires opt-in for a demonstrably unbounded
bare potential. Negative quartics need no such opt-in for the normal form.

## Declared molecular model

`V4` below denotes the supplied closed quartic polynomial. For medium and large molecules, the explicit `semidiagonal_model` retains all source-basis repeated-index quartics and sets the unacquired four-distinct coefficients to zero once. Complete cubics are retained. The proofs recover second-order states/operators of that specified model; they do not infer unknown complete-field wavefunctions. Transform the resulting entire tensor between bases, rather than truncating it again after each rotation. A full quartic field is retained as a supported comparison. See `docs/HDC_HAMILTONIAN_COMPLETION.md` for input semantics.

## Definition

Let `H0 = sum_a Ea Pa`, with distinct harmonic-energy projectors, and
`Vd = sum_a Pa V3 Pa`. For a cross block `A=Pa V Pb`, `Ea>Eb`, write
`A=L diag(u) R^dagger`, `d=Ea-Eb`. The existing regularized pair prescription
provides `s(d,u)>=0`, `g=sqrt(s*(d+s))` and

`theta(d,u) = atan2(g, d+s)`, with `0 <= theta <= pi/4`.

Define a map returning an anti-Hermitian generator and Hermitian block shifts:

- `S_ab = -L diag(theta) R^dagger`, `S_ba = -S_ab^dagger`;
- `K_aa += L diag(s) L^dagger`, `K_bb -= R diag(s) R^dagger`;
- all same-manifold generator blocks are zero.

There is no division by a small harmonic gap. Exactly degenerate states are
kept in the same projector and treated collectively. Zero singular values
contribute zero. Phases are retained by both singular-vector factors.

Apply this map first to `V3`, giving `(S1,K1)`. Form the order-two operator

`W = V4 + [Vd,S1] + [V3-Vd,S1]/2`.

Equivalently `W = V4 + [V3+Vd,S1]/2`. The extra half commutator with `Vd`
is necessary when cubic interactions exist inside a degenerate manifold.
Apply the same angular/self-energy map to the cross-manifold blocks of W,
giving `(S2,K2)`. Define

`D = H0 + Vd + sum_a Pa V4 Pa + K1 + K2`,

`U = exp(S1) exp(S2)`, `H_NF = U D U^dagger`.

D is block diagonal in harmonic manifolds and is diagonalized only within
those manifolds. Its small collective eigenproblems include the direct
quartic and kinetic terms and the covariant cubic self-energies. The global
quartic polynomial is NEVER diagonalized. K2 is an explicit higher-order
resummation of direct-quartic and multicubic effective couplings; it is not a
new empirical force constant. This model is distinct from conventional
pair-additive HDCPT2 and from the earlier variational completion.

Operators on one surface are `U^dagger O U`; for two surfaces they are
`Uf^dagger O_fi Ui`. All strengths use these same states and energies.

## Proof of perturbative consistency

Insert `lambda V3` and `lambda^2 V4`, at fixed nonzero gaps between distinct
harmonic manifolds. The pair expansions give

`S1 = lambda A1 + O(lambda^3)`,

`K1 = lambda^2 K1^(2) + O(lambda^4)`,

where `(A1)_mn = V3_mn/(En-Em)` between different manifolds. Then

`W = lambda^2 (V4 + [Vd,A1] + [V3-Vd,A1]/2) + O(lambda^4)`,

`S2 = lambda^2 A2 + O(lambda^4)`, `K2 = O(lambda^4)`.

The diagonal/projector blocks of K1^(2) are exactly the second-order
Van Vleck self-energy blocks. Thus D is the correct degenerate normal form
through order two. Expanding U gives

`U = I + lambda A1 + lambda^2 (A2 + A1^2/2) + O(lambda^3)`.

The Baker–Campbell–Hausdorff expansion of `U D U^dagger` therefore recovers
`H0 + lambda V3 + lambda^2 V4` through order two. In the nondegenerate case
this yields the normalized Rayleigh–Schrodinger coefficients, including
`c2_nn=-sum_m |c1_mn|^2/2`. The sign of V4 is unrestricted in this derivation.
Two-surface amplitudes consequently recover both second-order corrections
and the product of the first-order corrections. Independent regression tests
verify the expected cubic amplitude-error scaling, including negative V4.

## Other exact finite-model properties

- Anti-Hermiticity of S1/S2 makes U unitary, so states are orthonormal and
  transformed operators preserve adjoints, algebra, closure and spectral moments.
- SVD functional calculus makes S and K covariant under arbitrary unitary
  changes within a degenerate manifold. Commutators, exponentials and projector
  blocks preserve that covariance and molecular symmetry, including non-Abelian
  groups. No elementwise degenerate-state phases are discarded.
- For an isolated cubic pair with V4=0, W has no cross-manifold block. S2=K2=0
  and the new normal form reconstructs the same inverse-pair Hamiltonian
  exactly. For a pure off-diagonal quartic pair with V3=0 the second stage
  gives the analogous exact pair result. Exact degeneracies are collective
  blocks, rather than divisions by zero.
- Applying the construction independently to automatically detected
  noninteracting mode components and taking their tensor sum preserves
  separability. Performing a nonlinear global SVD map first would not suffice.
- Hot-band populations can be computed from the declared finite normal-form
  levels and then restricted without renormalization. TI/TD equality and
  detailed balance follow from the same spectral resolution.

## What is and is not converging

Increasing oscillator support tests the angular transformations and virtual
coupling sums, not variational exploration of the negative quartic tail.
For a fixed low harmonic manifold the order-two energy depends on a finite
polynomial-coupling neighborhood. Its perturbative contribution therefore
saturates once that neighborhood is included. The unitary resummation still
requires a numerical wavefunction/intensity convergence check.

This does not turn a negative local quartic into a globally confining PES, or
justify an infinite partition sum/high-energy spectrum of a truncated normal
form. Perturbative validity and the physical excitation window still matter.
The Wang–Landau energy representation remains a separate quadratic projection
with explicit assignments and residuals; it is not inferred from intensities.

The water/water-cation test uses unchanged negative quartic fields. The
previous direct variational extrapolation develops an intruder; the new
normal-form low manifolds and hot-band amplitudes are tested under a bounded
support sweep, with all numerical changes saved in the qualification report.
