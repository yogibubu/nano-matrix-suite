# ESALC-I tunneling kinetics

Protocol: `kinetics-esalc-tunneling.v1`.
KEYMAKER entry point:

```sh
keymaker --kinetics-tunneling REQUEST.json
```

Install the `matrix-kinetics[advanced-tunneling]` extra for native TRINITY
anharmonic and SENTINEL sampling services. This workflow consumes existing
fields; electronic structure, TS searches and IRC acquisition remain upstream.

## Scientific ownership and common field

GF owns the covariant path geometry; TRINITY owns the saddle normal form,
ground perturbative energy and HDC excitation model; SENTINEL owns integer
Wang–Landau sampling; KINETICS owns probabilities and thermal rate assembly.

All five methods accept the same native nonredundant ESALC-I saddle field:
`SonicVPT2Input` tensors F2/F3/F4 in hartree and G/G1/G2 in inverse amu, with
coordinate derivative indices last, supplied metric pseudopotential, explicit
quartic coverage, coordinate identity and electronic barrier energy origin.
Potential derivatives are ordinary partial derivatives, not already covariant.
One unstable saddle mode is required. The reactive mode is never quantized as
a bound oscillator or sampled as an integer occupation.

The workflow checks exact equality of SCT saddle F2/F3/G/G1 with this common
VPT2 field. Physical coordinates may be internal; a Cartesian reconstruction
is not required. Redundancies and rigid motions must already be removed.

## Anharmonic zero-point energy

Ground-only perturbation theory evaluates

`E0 = sum(omega)/2 + <0|H4|0> - sum[n != 0] |<n|H3|0>|^2 / (n.omega)`.

Every denominator is a positive sum of stable frequencies. There are no
Fermi-resonance denominators and no HDC regularization parameters. H3/H4
include the ordered G1/G2 kinetic terms and the supplied pseudopotential.
A resonance among excited states therefore does not prevent this ZPE evaluation.

SCT uses this perturbative ground energy when transverse fields are supplied;
otherwise the request explicitly produces the harmonic-ground variant.
HDCPT2 is used for excitation spacings and Wang–Landau partition functions.
The new adapters independently set the absolute ground origin to the
unregularized perturbative value, preserving the prescribed HDC excitation
spacings. This is an explicit combined model, not an assertion that the
regularized HDC vacuum equals the perturbative ZPE. Existing HDC solvers are
unchanged.

## SCT and ZCT

Methods: `sct`, `zct`.

Each node supplies a partial gradient/Hessian, G and G1; the stationary saddle
also supplies F3. Arc length is in bohr sqrt(amu), potential energy in cm−1.
The local connection is calculated from G/G1. With the covariant Hessian,
away from the saddle the curvature is `P G H_cov t / (dV.t)`.
At the stationary saddle, in a metric-orthonormal GF frame:

`k_j = -C_cov[j,r,r] / (lambda_j - 2 lambda_r)`.

The covariant cubic contains the connection/Hessian terms. Consequently a
nonlinear coordinate chart does not create spurious physical curvature.
The limit is tested against the near-saddle IRC and under coordinate changes.

Path-transverse modes reuse GF's `sonic_transverse_modes`. The path option
`transverse_mode_definition` defaults to `curvilinear_surface`: the ordinary
partial Hessian is projected onto `t.T g delta_q = 0` in the supplied internal
chart. Linear displacements in that chart describe a curved physical dividing
surface; its gradient-dependent coordinate-curvature term must be retained.
In particular, **do not subtract `Gamma.dV` for this vibrational analysis**.
The same subtraction is still required for physical IRC curvature.

`transverse_mode_definition: "covariant"` explicitly requests the earlier
Cartesian-equivalent transverse modes from `H_cov`. The two definitions agree
at stationary points but generally differ elsewhere. Old requests that omit
the option now use the curvilinear surface definition; select `covariant` to
reproduce the earlier definition. A path must use one definition at all nodes.
It is returned in path, node, thermal-correction and sampled CVT results.
There is no assertion of invariance under nonlinear changes of the internal
chart: `basis_id` must identify that chart. The physical IRC itself remains
defined by the kinetic metric, independently of this choice of transverse modes.

Example within the `path` object:

```json
"transverse_mode_definition": "curvilinear_surface"
```

The current
centrifugal-dominant SCT uses the curvature-direction harmonic frequency:

- `omega_eff^2 = sum_j (k_j/|k|)^2 omega_j^2`;
- `tbar = sqrt(K/omega_eff)`, `K = hbar^2/(amu bohr^2 hc)`;
- `m_eff/m = min(exp(-2 a - a^2 + (dtbar/ds)^2), 1)`, `a = |k| tbar`.

Turning distance remains harmonic even when the adiabatic energy contains
anharmonic ZPE. PCHIP interpolates the supplied single, monotone-sided barrier
and effective mass. Turning points and the imaginary action are integrated
inside that path. Above-barrier reflection uses the reflected subbarrier
probability, followed by the exact unit-transmission tail. ZCT sets the mass
ratio to one. SCT and Miller are alternative routes, not multiplicative factors.

`asymptotes_confirmed: true` is an owner assertion that the endpoints describe
the physical adiabatic asymptotes; the threshold is the higher endpoint energy.
The code cannot establish asymptotic validity from a finite path alone.
Multiple barriers, unstable transverse modes and non-IRC gradients are refused.
`maximum_curvature_turning_product` is reported; large curvature calls for a
separate LCT/instanton treatment rather than an accuracy claim for SCT.

Optional constrained `transverse_fields` must have the same harmonic spectrum
as the selected local GF transverse modes. Their F3/F4, restricted kinetic
metric derivatives and pseudopotential must describe that same constrained
surface and gauge; only agreement of the harmonic spectrum is checked by this
adapter. These are owner-prepared transverse fields,
not the full saddle field with an imaginary frequency made positive.
With `transverse_sampling`, HDC excitation partition functions are sampled at
all path nodes with the existing Wang–Landau implementation. CVT selects the
minimum classical canonical flux separately at each temperature; the ground
adiabatic SCT/ZCT correction multiplies that CVT rate. Independent replicas
report sampling error. Alternatively the caller supplies existing classical
CVT/TST rates containing their own partition functions and degeneracy once.

## Miller and Wang–Landau

Methods:

- `miller`: existing certified matrix-channel QNF transmission and N(E).
- `miller_hdc_enumeration`: exact enumeration of a finite HDC occupation domain.
- `miller_hdc_wang_landau`: the same domain sampled with existing SENTINEL code.

The matrix route retains resonant transverse channel coupling. The scalar
HDC route uses the prescribed occupation polynomial, not the eigenvalues of
the HDC matrix. These approximations have distinct labels.

For dimensionless real reactive action I, `P(I)=expit(2 pi I)`. At each action,
HDC supplies the transverse excitation polynomial and the perturbative vacuum
supplies its absolute origin, including the scalar barrier only once. A common
finite occupation domain is mandatory at every action point. Positive action
slopes are certified from the QNF action polynomial and finite-domain bounds;
action-dependent retained cubics needing another certificate are refused.

The finite-action thermal integral is evaluated by parts using the conditional
partition function Z(I):

`k_window = c/(beta Q_R) * [integral P'(I) Z(I) dI + P(lo)Z(lo) - P(hi)Z(hi)]`.

Finite-interval endpoint terms are retained. No TS partition or barrier factor
is multiplied a second time. All energies and Q_R share one origin. The lower
action endpoint may not put the ground channel below the supplied reactant
energy floor. Independent replicas report Monte Carlo standard error; grid,
occupation and local-field truncation are separate errors.

Results remain explicitly **finite action/energy windows**, with
`global_rate_claimed: false`. A local saddle Taylor expansion does not certify
deep-tunneling asymptotes. Interval, action-grid and occupation convergence
must be examined before using a result as a physical rate.

For a supplied N(E), KINETICS also evaluates `k(E)=c N(E)/rho_cm(E)` and its
finite-window thermal integral. DOS is states per cm−1; rates are s−1.

## Examples and qualification

Runnable synthetic requests are in `examples/kinetics/advanced_tunneling/`.
The numerical report is in `docs/reports/advanced_tunneling_20261023/`.
Qualification covers mathematical limits and software integration. Molecular
SCT/Miller benchmarks and an H/D reaction-path comparison remain distinct
scientific work; they are not claimed by this protocol registration.

References:

- [Bao and Truhlar, VTST framework, equations 79–86](https://truhlar.chem.umn.edu/sites/truhlar.chem.umn.edu/files/2022-05/1155ChemSocRev.pdf).
- [POLYRATE method and data requirements](https://comp.chem.umn.edu/polyrate/annCPC.htm).
- [Jackels, Gu and Truhlar, curvilinear reaction-path frequencies, JCP 102, 3188–3201 (1995)](https://doi.org/10.1063/1.468630).
- [Miller et al., saddle anharmonic constants and semiclassical transmission](https://doi.org/10.1016/0009-2614(90)87217-F).
