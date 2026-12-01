# Transverse HDC unitary completion at an index-one saddle

## Physical construction

The reactive degree of freedom retains its real, continuous action I. It is
not assigned a bound oscillator occupation. First compute the signed saddle
quantum normal form through order four, retaining a declared set of transverse
near resonances. Store its orders separately:

`H_s(I) = H_b0 + lambda*I + Z3(I) + Z4(I)`.

The cubic generator in this first step removes only the complementary
couplings. Its commutator contributions, including kinetic ordering terms,
are already in Z4. These terms must not be added a second time through a full
vibrational X matrix or a second application of the original cubic field.

For a finite transverse basis and fixed real I, form the Hermitian matrices
of Z3 and Z4. Apply the existing `complete_hdc_normal_form` construction to
these matrices with the harmonic transverse energies. Its angular generators
regularize the retained transverse couplings only. The result is

`H_HDC(I) = U_b(I) D_b(I) U_b(I)^dagger`.

This is the HDC **unitary extension**, not an assertion of equivalence to
conventional pair-additive scalar HDCPT2 in an interacting multistate manifold.
The scalar reactive energy and reactive-only quantum corrections are counted
once. Exactly degenerate transverse manifolds are treated collectively.
Negative quartic terms remain local Taylor data; the global quartic potential
is not diagonalized or stabilized by empirical higher-order terms.

## Order consistency

Scale the input cubic and quartic tensors as epsilon and epsilon squared.
The saddle canonical step gives `Z3=epsilon*R(V3)` and `Z4=O(epsilon^2)`.
Its order-four residual is `V4+{W3,V3+Z3}_M/2`, with W3 containing only removed
terms. In particular it contains no squared retained-cubic self-energy.

At fixed nonzero transverse gaps, the bounded HDC generator has first-order
limit `S_b1=epsilon*A_b1+O(epsilon^3)`. Its first self-energy is
`epsilon^2*K_b1^(2)+O(epsilon^4)`, precisely the remaining Van Vleck block
self-energy. Its second operator is
`Z4+[Z3+Z3_same,S_b1]/2`; the second angular generator is order epsilon squared.
Consequently composing the saddle and bath transformations recovers the
order-two transformed Hamiltonian and properties of the declared polynomial
model when the finite virtual neighborhoods are included. Removed and retained
cubic contributions are disjoint. Mixed removed/retained terms are already
included by the saddle commutator. The small-gap continuation beyond this
limit is the declared HDC model, not a perturbative identity at all couplings.

A supplied same-action operator in the saddle channel convention transforms
as `U_b^dagger O_s U_b`. Unitarity preserves adjoints, products and finite-space
closure. If an operator starts in the original coordinate convention, first
apply its saddle canonical transformation and prepare its channel matrix;
the HDC rotation does not replace that step. These are normalized transverse
states, not normalized states along the unstable scattering coordinate.
Action derivatives also require derivatives of U_b(I).

## Separability and model spaces

The implementation detects independent transverse mode components from the
supports of Z3 and Z4 and completes each component separately. Their results
are combined as a tensor sum/product, with the input row ordering restored.
This is required because the nonlinear global block map alone need not be
size consistent. A disconnected bath therefore requires a Cartesian-product
basis of its components; a nonfactorizing supplied space is rejected rather
than silently changing the completion. Connected components allow arbitrary
finite occupation sets. Memory and state budgets apply before allocation.

## API and CLI

```python
from matrix_trinity import (
    solve_transition_state_normal_form, solve_transition_state_hdc,
    transition_state_hdc_operator,
)
normal = solve_transition_state_normal_form(field, resonance_window_cm=200.)
hdc = solve_transition_state_hdc(normal, 0., bath_states, workers=2)
O_hdc = transition_state_hdc_operator(hdc, O_in_same_saddle_channel_basis)
```

The declared resonance window controls the partition of the local model;
200 cm^-1 is a reported choice, not an inferred molecular constant.

```sh
matrix trinity transition-state \
  examples/trinity/transition_state/hdc_fermi_channels.json --out hdc.json
```

The optional request `hdc` object accepts alpha, beta_cm2, mixing_weight and
workers, with the same defaults as the bound-state implementation. The result
contains the original saddle channels and separately labeled `hdc_channels`.

HDC energies depend nonpolynomially on I. The affine derivative certificate of
the polynomial saddle channel matrix does not apply to this new family.
Simultaneous HDC and transmission requests are therefore rejected. This
implementation qualifies fixed-action transverse spectra and operators, not
HDC transmission probabilities or full rates.

## Qualified example

The H2CO elimination example reuses the acquired B3LYP/6-31+G(d) semidiagonal
quartic model without new QC calculations, adjusted coefficients or fitting.
At I=0 and a 200 cm^-1 window the transverse HDC ground threshold is
3963.0491 cm^-1 above the electronic saddle. Using the previously completed
bound HDC neutral ground energy, 5788.2663 cm^-1, gives a local barrier of
84.8031 kcal/mol. The reference neutral result is reused from its saved
six/seven-quanta calculations. The six followed TS channels agree between
126 and 252 transverse states. This basis comparison does not estimate
omitted quartic, kinetic-curvature or electronic-structure errors.

The largest-character transverse excitations are 750.0305, 876.1430,
1204.2177, 1881.6161 and 3078.2094 cm^-1. These are local fixed-action channel
excitations. They are not asserted to equal the GDV TS frequency convention
or observed transition frequencies. The 200 cm^-1 resonance partition, local
rectilinear kinetic model, uncommitted source hashes, spectra, eigenvectors
and operator-closure check are archived with the molecular evidence.

Regressions cover a pure saddle, collective exact degeneracy, recovery of the
nonresonant energy through second order, property closure and adjoints,
separability in arbitrary input row order, rejection of incomplete product
spaces, perturbation-order provenance, and native workflow controls. The
combined saddle/adapter/HDC suite has 30 passing tests.
