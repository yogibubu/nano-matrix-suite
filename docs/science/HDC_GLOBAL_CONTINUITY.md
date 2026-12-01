# Continuous operator completion for changing geometries and electronic methods

## Scientific definition

The production choice `formulation="continuous_normal_form"` uses a fixed
oscillator model space and a positive width sigma held fixed throughout a
continuation. This width specifies a smooth contact transformation; it never
selects a resonance or removes a matrix element. The legacy scalar HDCPT2
polynomial and the earlier normal form retain their explicit names.

For the harmonic operator H0, cubic interaction V, and quartic interaction W,
let d_ab=E_a-E_b and define

    f_sigma(d) = (1-exp[-d^2/sigma^2])/d, f_sigma(0)=0,
    g_sigma(d) = exp[-d^2/sigma^2],
    S_ab = -f_sigma(d_ab) V_ab,
    R_ab = g_sigma(d_ab) V_ab.

The implementation uses expm1 at small gaps. Since f is odd, S is
anti-Hermitian. Since g is even, R is Hermitian. All interactions R remain in

    K = H0 + R + W + [V+R,S]/2,
    U = exp(S), H_eff = U K U^dagger.

The eigenvectors C of K give physical functions T=UC. Energies are the
corresponding eigenvalues of K, and every property uses T_f^dagger O T_i.
This is a joint operator prescription, rather than attaching scalar HDC
energies to independently refined physical eigenvectors.

## Continuity and covariance

The removable value of f at zero follows from its entire power series
f(d)=d/sigma^2-d^3/(2 sigma^4)+... . Thus S, R, K, U and H_eff are continuous
(and analytic for analytic finite input matrices and fixed sigma). Exactly
zero gaps and couplings use the same formulas as all other values. The model
space is a global shell independent of graph connectivity or resonance tests.

Equivalently S=-f_sigma(ad_H0)V and R=g_sigma(ad_H0)V. Functional calculus of
the commutator gives covariance under a common unitary change of basis,
including arbitrary rotations within degenerate harmonic manifolds. The
implementation uses the harmonic eigenbasis, with no grouping of equal roots.

Weyl's bound makes the ordered eigenvalues continuous. A separated collective
spectral projector follows from the resolvent contour integral and is
continuous. At a true degeneracy the transported object is the collective
subspace; rotations inside it act on the energy matrix and properties together.
Boltzmann-weighted and broadened spectral responses depend on these invariant
objects. Different QC methods are compared after transporting all input
operators to a common coordinate/basis gauge; a smooth interpolation of those
operators is treated by precisely the same map.

## Mechanical perturbation order

Write V=lambda V3 and W=lambda^2 V4. Then S=lambda S1 and
R=lambda(V3+[H0,S1]). Expanding U K U^dagger through order lambda^2 yields
H0+lambda V3+lambda^2 V4: the order-two commutators cancel identically.
This holds for every fixed positive sigma, including when residual R is
nonzero. The width dependence is a higher-order completion choice and can be
reported by a fixed-width sensitivity study without fitting it to observations.
The default width is 100 cm^-1 for all molecular examples.

## Quadratic diagonal and residual couplings

Normal-ordered cubic ladder monomials have harmonic commutator gaps independent
of occupation. The filtered generator remains cubic (including contracted
linear terms). Its commutator with a cubic polynomial has degree at most four.
Consequently the number-diagonal of K is an explicit quadratic polynomial X.
Its cubic self-energy contribution is

    sum_m |V_nm|^2 (1-exp[-2 d_nm^2/sigma^2])/d_nm,

with zero limit at d_nm=0. Complete virtual monomial actions determine the
0/1/2-quanta anchors before projection. `sam_continuous_hdc_polynomial_energy`
returns that quadratic diagonal. The spectral calculation retains the residual
off-diagonal interactions: their avoided-crossing eigenvalues are distinct
from the diagonal occupation polynomial used alone in state counting.

## Qualification

Focused tests cover the exact crossing, degenerate-subspace covariance,
operator closure, second-order reconstruction, method/geometry homotopies,
and the quadratic diagonal beyond the fitting anchors. The same production
entry point accepts potential and kinetic-metric terms through the existing
canonical monomial machinery. The model space and regularization width are
fixed throughout a continuation; changing a numerical basis is a separate
convergence calculation.
