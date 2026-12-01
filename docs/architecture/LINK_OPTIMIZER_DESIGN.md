# LINK optimizer architecture (protocol 2.6.0)

Status: implemented and unit/regression tested; production benchmark validation
is recorded separately from this immutable algorithm contract.

## Fixed scientific inputs

The optimizer does not rebuild coordinates during a run. ORACLE supplies topology,
SMITH supplies one frozen nonredundant SONIC chart, and the electronic backend
supplies energy, returned Cartesian geometry, and Cartesian gradient. Backend
geometry and gradient are brought into the MATRIX frame together before projection.

The canonical internal seed is the Cartesian Lindh-1995 approximate-normal-
coordinate (ANC) model. Swart--Bickelhaupt curvature is added only for
coordinates supported by special edges, centers, or fragment relations declared
by ORACLE/SMITH; LINK does not recognize molecule, backend, symmetry, or
hapticity names. These special terms are always built in a complete SMITH
pseudo-bond source chart, independently of whether the active intermolecular
chart uses pseudo-bonds or exponential mappings. The total Cartesian model is
point-group averaged and transformed once to active SONIC. Fischer--Almloef is
attempted only if this seed fails the frozen finiteness, positive-curvature, or
condition-number audit. A coefficient pseudoinverse is not an admissible
substitute, and soft/stiff metadata never deletes physical Hessian couplings.

An explicitly declared compatible lower-level Hessian may instead seed a run.
It can be a labelled SONIC restart or a Cartesian Hessian read through a
supported QM adapter. LINK aligns the backend geometry and tensor to the frozen
molecular frame and applies the linear Cartesian-to-SONIC congruence. This seed
deliberately omits B-prime. B-prime belongs to an exact physical curvilinear
Hessian transformation away from stationarity, is supplied by ARCHITECT, and
is never included implicitly in a guess.

## One step algorithm

Every ordinary macroiteration uses a restricted-step rational-function
optimization (RS-RFO) model. Far from a minimum, the same physical model yields
one full-metric Cauchy step. Starting at iteration 5, minimum searches may use
controlled GDIIS from the stable suffix of accepted states; rank, coefficient,
and Cartesian trust safeguards fall back to RS-RFO. There is no line search,
backend switch, or molecule-specific policy. For SONIC displacement `s`,
gradient `g`, and Hessian `H`, RS-RFO uses the augmented problem

```text
[ H   g ] [v]       [v]
[ g^T 0 ] [a] = mu  [a] ,       s = v/a .
```

The complete physical Wilson metric is formed from the current Cartesian
tangent in bohr. The Hessian and gradient are represented in its orthonormal
chart, making the step invariant to nonsingular recombinations and rescalings
of the active coordinates. A scalar shift is solved so that the *realized*
Kabsch-aligned Cartesian RMS displacement after the nonlinear SONIC
back-transform satisfies the trust radius. The back-transform must converge to
the requested SONIC target before an electronic calculation is launched.

## One electronic evaluation per macroiteration

An ordinary macroiteration launches exactly one new energy/gradient calculation.
For every finite, chemically valid returned geometry, that point becomes the next
iterate. The ratio

```text
rho = (E_k - E_{k+1}) / ( -g_k^T s - 1/2 s^T H_k s )
```

controls the next trust radius and Hessian update, not a cascade of additional
electronic trial points. This matches the cost model of standard electronic-
structure optimizers and permits small, model-consistent energy increases away
from the quadratic region.

A point is rejected if the electronic calculation fails, the returned
geometry/gradient is non-finite, the nonlinear coordinate residual violates its
contract, atoms cross the validated short-contact limit, or a resolved energy
increase violates the trust-controller contract. Rejection restores the
previous accepted state, contracts the trust radius from the realized rejected
displacement, and does not update the Hessian.

Initial trust radius is 0.10 angstrom Cartesian RMS and the allowed interval is
`[1e-4, 0.30]` angstrom. For a valid accepted point:

- `rho < 0.10`: next radius is `0.5 * min(radius, realized RMS)`;
- `0.10 <= rho < 0.75`: radius is unchanged;
- `rho >= 0.75` and the step reached at least 80% of the radius: multiply by
  `sqrt(2)`, capped at the maximum.

These constants are method constants and must be tested as a set, not tuned per
molecule.

## Hessian update

The stored Hessian is always the unconditioned symmetric physical or secant
model. A minimum uses full Powell-damped BFGS; a transition-state search uses
the canonical Murtagh--Sargent--Powell/Bofill update. Both operate in the frozen
SONIC chart on realized coordinate and transported-gradient differences.
Post-update eigenvalue flooring is forbidden because it destroys the secant
equation.

Spectral floors and the requested minimum/first-order-saddle index are applied
only to the ephemeral full-metric model used to compute a step. If a minimum
starts from a Hessian whose complete full-metric generalized spectrum is not
numerically positive definite, the positive step model is the mathematically
admissible base for the BFGS update; a positive value of `s^T H s` alone is not
sufficient. The resulting stored Hessian still satisfies the secant. A numerically invalid update preserves the
last finite stored model. Repeatedly poor model ratios rebuild the declared
chemical seed at the current geometry. A coordinate-metric diagonal is never
used as a force-constant reset, and no family-dependent equilibration is
performed.

## Convergence

Normal LINK convergence requires all five tests simultaneously: energy change,
maximum and RMS Cartesian force, and maximum and RMS Kabsch-aligned Cartesian
displacement. `tight` changes only these stopping thresholds. It never changes
the step algorithm, initial Hessian, acceptance policy, or backend input.

## Required validation before becoming production

One unchanged implementation must pass:

- xTB stress tests spanning rigid, flexible, cyclic, metallic, open-shell and
  transition-state cases;
- water, glycine, malonaldehyde, a flexible sugar and a cyclic molecule;
- water dimer and intermolecular complexes with exponential mapping and
  pseudobonds where chemically applicable;
- ORCA, PySCF and eT backend smoke/representative cases from identical
  geometries;
- near-minimum and deliberately poor starting geometries;
- the frozen normal convergence protocol;
- explicit Hessian restart and multilevel geometry/Hessian transfer.

Each table reports accepted macroiterations, hard rejections, energy/gradient
evaluations, final energy and force norms, Kabsch RMSD to references, and Hessian
provenance. Failed or different-minimum runs remain visible.

## Primary references

- R. Lindh, A. Bernhardsson, G. Karlstroem, and P.-A. Malmqvist,
  *Chem. Phys. Lett.* **241** (1995) 423--428,
  DOI 10.1016/0009-2614(95)00646-L.
- M. Swart and F. M. Bickelhaupt, *Int. J. Quantum Chem.* **106** (2006)
  2536--2544, DOI 10.1002/qua.21049.
- T. H. Fischer and J. Almloef, *J. Phys. Chem.* **96** (1992) 9768--9774,
  DOI 10.1021/j100203a036.
- V. Bakken and T. Helgaker, *J. Chem. Phys.* **117** (2002) 9160--9174,
  DOI 10.1063/1.1515483.
- H. B. Schlegel, *WIREs Comput. Mol. Sci.* **1** (2011) 790--809,
  DOI 10.1002/wcms.34.
- J. M. Bofill, *J. Comput. Chem.* **15** (1994) 1--11,
  DOI 10.1002/jcc.540150102.
