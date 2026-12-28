# Coupled occupation energies over the complete statistical domain

## Inputs and shared implementation

Use the acquired HDCPT2 ground energy, fundamentals and symmetric matrix of
diagonal and mixed anharmonic constants. The owner is
`matrix_sentinel.occupation_regularization`; the resident parallel
`sample_integer_windowed_wang_landau` accepts `regularization_eta` explicitly.
The default sampler behavior is unchanged when this argument is absent.

All occupations retain every supplied mixed constant. No boundary shell turns
the mixed energy into a sum of independent constant-gap reservoirs. The same
energy definition is used in the compiled Markov moves, window initialization,
observables and independent checks.

## Positive completion

Write the excitation energy as `P(n) = A(n) + B(n)`, where

\[
A(\mathbf n)=\sum_i(\nu_i-X_{ii})n_i,\qquad
B(\mathbf n)=\sum_i X_{ii}n_i^2+\sum_{i<j}X_{ij}n_i n_j.
\]

Require every coefficient of A to be positive. For a prescribed
`0 < eta < 1/2`, use

\[
E_\eta(\mathbf n)=
\begin{cases}
A+B,& B\geq-\eta A,\\
(1-2\eta)A+\eta^2A^2/(-B),&B<-\eta A.
\end{cases}
\]

Set the ground excitation to zero. The completion matches the value and first
derivatives at the boundary. Along any nonnegative occupation ray, it is the
tangent continuation of the quadratic energy at `B/A = -eta`.
It obeys the global bound `E_eta >= (1-2 eta) A`, so the canonical trace is
finite at every positive inverse temperature. It also increases strictly along
each nonzero occupation ray. This statement does not assert positive individual
forward gaps at every multidimensional occupation.

The standard choice is `eta = 1/4`. It is an explicit model parameter, selected
without molecular reference rates. Verify how much thermal weight actually
reaches the continued region. Reject inputs that would alter acquired finite
manifolds or violate the positive linear minorant.

## Statistical calculation and numerical checks

1. Use the linear minorant to choose an occupation cap covering the entire
   requested energy window and a Chernoff bound for the excluded energy range.
2. Adapt overlapping replica-exchange Wang–Landau windows, then freeze the bias.
   Preserve checkpoints and extend the frozen measurement when necessary.
3. Normalize with a finite exact low-energy band when economical.
   `exact_low_energy_states` enumerates every candidate allowed by the minorant,
   filters by the actual energy, and enforces an explicit candidate budget.
   Above that band retain the frozen WHAM DOS; below it use the exact trace.
4. Compare the partition with normalized geometric importance sampling. An exact
   simpler partition can be a paired control variate; this is a numerical
   check, not an electronic or kinetic calibration.
5. Report independent-ladder errors, the energy-range bound, high-occupation
   weight and weight in the regularized region separately.

## Kinetic propagation

For each frozen-stage occupation, evaluate its acquired full coupled saddle
field and its transported internal-coordinate path fields. Do not inherit a
boundary occupation's reactive coefficients. Reuse the common SCTST–SCT
continuation and effective mass. If the local reactive slope or curvature is
inadmissible, use its SCT path and report the contribution of these channels;
do not change the sign or remove their statistical weight.

Follow the acquired periodic torsional DVR levels along the path and retain the
existing quantum rotational measure. Gaussian energy integration uses the
resident transmission kernel, with analytic integration where that kernel is
exactly one. Bound any omitted DVR levels by unit transmission. Check the energy
quadrature and spatial resolution with the same occupations and statistics.
Correct reactant and saddle occupation traces consistently.

Numerical convergence of this complete statistical model is distinct from
independent spectral accuracy on the original molecular PES. The mixed
coefficients are acquired local information; coercivity does not provide a
variational error bound on a global multidimensional molecular spectrum.
