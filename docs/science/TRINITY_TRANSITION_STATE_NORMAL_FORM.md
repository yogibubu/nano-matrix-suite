# Index-one transition states in TRINITY

## Physical model

An input must describe a stationary saddle with exactly one negative signed frequency and a positive Wilson kinetic metric. Cartesian/modal fields and native ESALC F2/F3/F4, G/G'/G'' fields are supported. Signed Wilson GF modalization uses absolute curvatures only for the displacement scale. The negative curvature is retained in the quadratic Hamiltonian.

In dimensionless coordinates, the reactive quadratic term is `lambda*(p_r^2-q_r^2)/2`. Introduce `u=(p_r+q_r)/sqrt(2)`, `v=(p_r-q_r)/sqrt(2)`, so `{u,v}=1` and the reactive action is `I=uv`. Stable modes use `z=(q+ip)/sqrt(2)`, `zbar=(q-ip)/sqrt(2)`. `H2=lambda*I+sum(omega*z*zbar)`; bound transverse actions have eigenvalues `n+1/2`. The reactive action is continuous and is not an oscillator occupation or a zero-point energy assigned to an imaginary mode.

The module accepts the complete or explicitly declared `semidiagonal_model` quartic polynomial. Truncation is defined in one identified acquisition basis, and that entire polynomial is subsequently transformed. Complete cubic interactions, including reaction/bath couplings, are kept. No coefficient is molecule-specific.

## Order-four quantum normal form

The input potential factors F3/6 and F4/24 and ordered kinetic factors G1*p*q*p/2 and G2*p*q*q*p/4 are reused from TRINITY. Their complete ordered products are converted to Weyl symbols by exact star multiplication. This retains quantum constants that would be lost by treating momentum products as commuting.

For a monomial `u^a v^b prod(z_j^alpha_j zbar_j^beta_j)`, the quadratic homological divisor is

`D=lambda*(a-b)+i*sum(omega_j*(beta_j-alpha_j))`.

Retain monomials with `a=b` and `abs(stable_gap)<=resonance_window_cm`; solve `W=-coefficient/D` for the others. The default window is 1e-8 cm^-1. A larger declared window retains near-resonant bath interactions explicitly. It defines a partial resonant normal form, not division by a regularized or empirical denominator. Pure reactive imbalances cannot cause stable-mode Fermi poles because the real part of the divisor is nonzero.

The first step gives Z3 and W3. The second operates on

`V4 + {W3,V3+Z3}_M/2`,

where the Moyal bracket includes its third-derivative quantum contribution. It gives Z4 and W4. The resulting operator is `H_NF=H2+Z3+Z4`. Every retained term commutes with the reactive action. The construction is an order-four saddle normal form, distinct from the bounded HDC completion for bound vibrational states. It provides a perturbative local scattering model, not an exact global reaction-path Hamiltonian.

## Transverse channels and transmission

A user supplies a finite set of stable-mode occupations. Quantization forms the small Hermitian channel matrix `H(I)=A+I*B+I^2*C`, retaining couplings between bath states. Weyl ordering is essential: `Weyl(u^2*v^2)=I_hat^2-1/4`, whereas a stable same-mode square gives `Weyl((z*zbar)^2)=J_hat^2+1/4`. Ordered ladder products are evaluated before the final selected-space projection.

For each selected channel, solve its eigenvalue equation `E_k(I)=E`, then evaluate `T_k=expit(2*pi*I)`. Actions are measured in hbar units. A finite declared interval is mandatory. Since `H'(I)=B+2*I*C` is affine, positive-definiteness at both endpoints certifies monotone eigenvalue branches on that interval. Nonmonotone intervals and unbracketed energies are rejected; no root extrapolation or silent transmission saturation is returned. The cumulative probability sums only the declared channels.

The quantum Lie property transformation is also available: `O+{W3,O}_M+{W4,O}_M+{W3,{W3,O}_M}_M/2`. Reactive dependence is retained. This is not a bound-state Franck-Condon factor for the unstable coordinate and does not supply normalized reactive oscillator states.

## API and command

```python
from matrix_trinity import (
    TransitionStateField, solve_transition_state_normal_form,
    transition_state_channels, transition_state_transmission,
)
field = TransitionStateField.from_trinity(native_esalc_field)
nf = solve_transition_state_normal_form(field, resonance_window_cm=20.0)
thresholds = transition_state_channels(nf, 0.0, bath_states)
result = transition_state_transmission(
    nf, energy_cm, bath_states, channels=[0], action_interval=(-1.0, 1.0),
)
```

Gaussian saddle fields can be acquired directly without interpreting the printed complex `FI` values as real derivatives:

```python
field = TransitionStateField.from_gaussian_anharmonic(
    "saddle_anharm.log",
    omitted_terms="printed_threshold_model",
    quartic_coverage="semidiagonal_model",
)
```

The general `matrix_gaussian.saddle_qff.read_gaussian_saddle_qff` adapter also returns acquisition diagnostics. It applies the explicit Gaussian H/A equivalence table, retains the negative quadratic curvature, and uses the modulus of each reduced coefficient with the sign of the real physical derivative. Both physical columns (attojoule/angstrom and hartree/bohr) must agree within their printed rounding intervals after positive absolute-frequency coordinate scaling. Odd unstable-mode parity must agree with the `Im.Val.` flag. Ambiguous signs, inconsistent units, missing mappings, duplicate derivatives, failed calculations and undeclared model truncations are rejected.

The omission policy is explicit: unprinted coefficients are closed at zero in a **printed-threshold model**, not asserted to vanish exactly. The source print threshold and omitted four-distinct quartic model are recorded. The fixed polynomial is then transported as a whole; it is not retruncated after a coordinate transformation. This adapter supplies the rectilinear potential field; it does not acquire kinetic curvature or rotational corrections.

The 20 cm^-1 window above is an illustrative user choice, not a molecular default. For near resonances the chosen window and the finite bath basis are physical/model inputs and must be reported.

```sh
matrix trinity transition-state \
  examples/trinity/transition_state/coupled_saddle.json \
  --out /tmp/coupled-saddle.json
```

The example is synthetic, not H2CO. The JSON schema is `docs/schemas/matrix.trinity.transition_state_request.v1.json`. Metric behavior must be explicit: `constant` rejects nonzero derivatives, while `curvilinear` requires both. Output preserves model labels, the resonance window and input hash. Sparse polynomial terms, cached monomial contractions and conjugate-factor indexing avoid constructing a global reactive oscillator basis. Explicit term, contraction, channel-state and matrix-memory budgets fail before an incomplete result is presented.

## Scope and qualification

The low-order formulation follows Miller et al. (1990) and the quantum-normal-form framework of Waalkens, Schubert and Wiggins (2008). Stable resonances remain channel matrices; the nonresonant limit reduces to the usual scalar action expression. Canonical covariance requires a fixed supplied field and a symmetry-preserving retained bath space; the source-basis quartic truncation is not itself invariant under arbitrary changes of coordinates.

Analytic controls include the parabolic barrier, cubic/quartic one-dimensional quantum corrections, a coupled saddle checked against independent complex-scaled Rayleigh-Schrödinger matrix algebra (including ordered kinetic derivatives), stable Fermi resonance retention, a rotation of degenerate bath coordinates, the signed GF adapter, and native CLI entry. These checks qualify the implemented local algebra and conventions. They do not establish a full molecular rate, IRC connectivity, recrossing correction, or accuracy far from the saddle.

A molecular application is now archived in the HDCPT2-extension manuscript repository at `numerical_evidence/h2co_elimination_ts/`. The GDV B3LYP/6-31+G(d) saddle has one imaginary mode and a normally terminated anharmonic field acquisition. Its inverse IRC reaches H2CO; its forward IRC completes 43 points to H2+CO before a corrector failure in the dissociative region. This limitation is retained in the evidence.

For the rectilinear potential-only semidiagonal model, a declared 200 cm^-1 partial bath-resonance window gives a lowest transverse channel threshold at I=0 of 3963.0491 cm^-1 above the electronic saddle, 44.4090 cm^-1 below the harmonic transverse value. With the same potential-only VPT2 convention for the reactant ground energy, the local ground-channel barrier is 84.7868 kcal/mol. It is not the GDV TS zero-point output or a rate. Six tracked low channels change by less than 1e-8 cm^-1 between total-occupation bounds four and five (126 and 252 bath states); reactive canonical sign reversal leaves the channel operator unchanged. These are basis and convention checks, not an estimate of the errors from the omitted quartic terms, coordinate curvature or the electronic method. General theory belongs in TRINITY; the JPCL Letter may use this separately qualified H2CO -> H2 + CO application.

References:
- Miller, Hernandez, Handy, Jayatilaka, Willetts, Chem. Phys. Lett. 172, 62-68 (1990), https://doi.org/10.1016/0009-2614(90)87217-F
- Waalkens, Schubert, Wiggins, Nonlinearity 21, R1-R118 (2008), https://doi.org/10.1088/0951-7715/21/1/R01

## HDC extension of transverse channels

The optional fixed-action HDC unitary completion is described in [TRINITY_TRANSITION_STATE_HDC.md](TRINITY_TRANSITION_STATE_HDC.md). It acts only on retained transverse couplings, uses separate Z3/Z4 records to prevent double counting, and keeps the reactive action continuous. Its action dependence does not inherit the polynomial transmission certificate.
