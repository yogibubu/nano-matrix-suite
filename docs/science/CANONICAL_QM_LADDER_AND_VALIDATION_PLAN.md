# Canonical QM Ladder and Validation Plan

**Status:** approved scientific design; implementation and validation pending

**Scope:** MATRIX electronic-structure preparation, LINK optimization and Hessian acquisition

**Applies to:** command-line workflows and the identical workflow invoked by KEYMAKER

**Last updated:** 2026-08-17

**Does not modify:** the frozen LINK optimizer protocol or legacy calibrated electronic-structure workflows

## 1. Purpose

This document records the complete set of decisions for the new canonical
electronic-structure hierarchy.  It also defines the validation work that must
be completed before the hierarchy can become a frozen executable manifest.

The hierarchy is intended to provide a coherent sequence of increasingly
accurate geometries, gradients, Hessians and final energies while remaining
portable across the laptop, MAC-STUDIO and Linux hosts.  Every stage must use
the same ORACLE, SMITH, LINK, APOC and MATRIX-QM contracts.  A backend supplies
electronic-structure properties; it must not select or modify the optimizer.

This is a decision record, not an assertion that the current code already
implements every item below.

## 2. Governance and non-negotiable rules

1. Existing implementations must be inspected and reused before any new
   algorithm is introduced.
2. Molecule-specific, backend-specific and method-specific optimizer patches
   are forbidden.
3. The scientific protocol may depend only on declared physical,
   mathematical and capability information.  It may not depend on a molecule
   name, a backend name used as a proxy for capability, or the machine name.
4. The same versioned manifests must be used by the CLI and KEYMAKER.
5. A frozen manifest is never edited in place.  A scientific change requires
   a new version, explicit review and explicit approval.
6. Unsupported combinations fail before a calculation is launched.  MATRIX
   must never substitute a method, basis, reference, state model, derivative
   type, ECP or correction silently.
7. External QM source code is never modified.  MATRIX operates through public
   input, output and restart interfaces.
8. Every result records the exact protocol and software provenance required
   to reproduce it.

## 3. Namespace and legacy continuity

The PRE0/L0--L4 names in this document define a new, self-contained QM ladder.
The repository already contains older L0/L1 labels used by calibrated LCB26,
ORACLE, GDV and spectroscopy workflows.  Those records remain valid in their
original namespaces and must not be reinterpreted silently.

Existing double-hybrid methods and their calibrated workflows are retained
unchanged for continuity and reproducibility.  They are not reclassified as
members of the new PRE0/L0--L4 hierarchy and must not be selected automatically
as:

- a canonical ladder rung;
- a geometry or Hessian preconditioner;
- a CBS or core--valence correction level; or
- a replacement for an unsupported canonical level.

The newly defined `DL2` profile is a separate, explicitly requested alternative
to canonical L2.  It does not rename, overwrite or reinterpret any historical
double-hybrid result.  Likewise, `FL4` and `PL4` are explicit reduced-cost
alternatives to L4 rather than automatic replacements for canonical L4.

Migration therefore requires a new manifest schema or an explicit namespace,
not a rewrite of historical manifests or data.

## 4. Canonical electronic-structure hierarchy

PRE0 is a preparation layer, not a reported scientific accuracy level.

| Rung | Ground state | Closed-shell excited state | Basis | Role |
|---|---|---|---|---|
| PRE0 | GFN2-xTB | not a target excited-state level | native | geometry/Hessian preparation only |
| L0 | HF | CIS, equivalently TDA-HF | STO-3G | first ab initio rung |
| L1 | PBE0-D3(BJ)-ATM | TDA-PBE0-D3(BJ)-ATM | def2-SVP | DFT rung |
| L2 | MP2 | unsupported | def2-TZVP | second-order correlation rung |
| L3 | CCSD | EOM-CCSD | def2-TZVP | coupled-cluster rung |
| L4 | CCSD(T) | CC3 | def2-TZVPP | highest canonical valence rung |

The larger L4 valence basis is mandatory because the L4 CBS correction uses
the consistent `def2-TZVPP`/`def2-QZVPP` pair.  `def2-TZVP` is therefore not
the canonical L4 basis.

### 4.1 Applicability domain

The initial canonical ladder is a single-reference, valence-state protocol.
Ordinary neutral species, conventional ions and valence excited states are in
scope.  Rydberg states, dipole-bound states, very diffuse anions and cases with
strong multireference character require a separately versioned augmented or
multireference profile.  MATRIX records the relevant orbital-extent,
spin-contamination and coupled-cluster diagnostics and fails closed when a
requested combination is outside the certified domain; it never inserts
diffuse functions or changes the electronic-structure model silently.

### 4.2 Explicit lateral profiles

The following profiles are available only when requested explicitly.  They do
not change the canonical ladder and their labels must be retained in every
derived result.

| Profile | Ground-state definition | Basis | Initial backend | Derivative status |
|---|---|---|---|---|
| DL2 | revDSD-PBEP86-D4 | def2-TZVP | ORCA | analytic gradient, pending certification |
| FL4 | FNO-CCSD(T) | def2-TZVPP | PySCF candidate | energy-only until a complete FNO gradient is certified |
| PL4 | DLPNO-CCSD(T1), TightPNO | def2-TZVPP | ORCA | energy-only; LINK numerical gradient |

`DL2`, `FL4` and `PL4` are initially ground-state, closed-shell profiles.
Open-shell or excited-state variants remain unsupported until their exact
reference, method and derivative semantics have been certified separately.
All three profiles inherit the central frozen-core convention.  FL4 and PL4
also inherit the L4 CBS, CV and BSSE definitions, but their final labels remain
`FL4` and `PL4`.  DL2 is an alternative valence model at the L2 position and
does not receive L4-only corrections automatically.

For PL4, the triples definition is the iterative perturbative correction.  The
ORCA mapping is `DLPNO-CCSD(T1)`, not the less accurate semicanonical `(T0)`
path selected by ORCA's shorter `DLPNO-CCSD(T)` keyword.  A future Psi4 mapping
must account for the fact that Psi4's `dlpno-ccsd(t)` denotes its iterative
triples implementation.  Backend keywords are therefore mappings to the
profile, not definitions of the profile.

## 5. Spin-reference policy

### 5.1 Closed-shell systems

Closed-shell systems use the ordinary restricted formulation appropriate to
each rung.

### 5.2 Open-shell ground states

Open-shell ground states use restricted-open-shell references at every rung
except the level containing perturbative triples:

| Rung | Open-shell ground-state formulation |
|---|---|
| L0 | ROHF/STO-3G |
| L1 | restricted-open-shell PBE0 (ROKS/RO-PBE0)/def2-SVP with D3(BJ)-ATM |
| L2 | ROMP2/def2-TZVP |
| L3 | ROCCSD/def2-TZVP |
| L4 | UCCSD(T)/def2-TZVPP |

`UCCSD(T)` is the explicit exception for the perturbative-triples rung.  It is
not permissible to replace L0--L3 silently by unrestricted variants.  Exact
backend-native semantics and restart conversions must be verified; a keyword
that merely has a similar name is not sufficient.

The initial restricted-open-shell domain is a high-spin, single-determinant
state.  L1 therefore means high-spin ROKS-PBE0.  L2 means MP2 from
semicanonical ROHF orbitals, and L3 means CCSD from the same explicitly
semicanonicalized ROHF reference.  Backend implementations with inequivalent
ROHF effective Hamiltonians or correlation definitions are distinct
capabilities until numerical equivalence is certified.

At L4, the converged L3 restricted-open orbitals are mapped into an unrestricted
initial guess, after which an independently converged and stability-checked UHF
reference is mandatory before UCCSD(T).  The open-shell MP2 CBS and CV
increments remain based on the certified semicanonical ROHF-MP2 definition;
the unrestricted exception is confined to the perturbative-triples valence
term.

Spin expectation values, reference stability, orbital occupations and the
restricted-to-unrestricted L4 hand-off must be retained in provenance.  Spin
diagnostics inform the result but do not trigger an unapproved method change.

### 5.3 Excited open-shell systems

- L0 uses spin-flip TDA (SF-TDA).
- Higher open-shell excited-state combinations are capability-gated and must
  not be enabled before method- and gradient-level validation.
- L4 open-shell excited states are currently `unsupported`.

## 6. Dispersion convention

L1 uses PBE0-D3(BJ) with the three-body Axilrod--Teller--Muto term enabled.
The canonical parameters are explicit and backend-independent:

| Parameter | Value |
|---|---:|
| `s6` | 1.0 |
| `s8` | 1.2177 |
| `a1` | 0.4145 |
| `a2` | 4.8593 |
| `s9` | 1.0 |
| damping exponent `alp` | 14.0 |

No backend default may replace these values.  Energy and gradient evaluations
must include the same two-body and ATM terms.  The implementation must verify
that a backend's native convention and the shared `simple-dftd3` convention
produce the same correction before native execution is accepted.

## 7. Basis sets and pseudopotentials

1. Karlsruhe orbital bases are used exactly as named in the ladder.
2. When the relevant Karlsruhe basis is paired with a recommended `def2-ECP`,
   that ECP is mandatory and its exact identity is recorded.
3. If any atom in the system is represented by an ECP, the complete molecular
   core--valence correction is disabled.  A partial atom-by-atom CV correction
   is forbidden.
4. Missing basis data cause a fail-closed diagnostic.  MATRIX then asks
   whether the user authorizes retrieval from Basis Set Exchange.
5. If authorized, retrieval, conversion and installation are automatic.  The
   stored record includes the canonical basis name, BSE version, element set,
   source and content hash.
6. eT receives externally retrieved bases in Gaussian94 (`G94`) format.
7. A missing element must never cause substitution by a nearby basis family.

## 8. Frozen-core convention

Frozen core is mandatory for the principal correlated L2--L4 valence
calculations.  The electron partition is generated centrally by ORACLE/MATRIX,
not inherited from backend defaults.

| Elements | Frozen electrons in the valence calculation |
|---|---:|
| H--He | 0 |
| Li--Ne | 2 (`[He]`) |
| Na--Ar | 10 (`[Ne]`) |
| K--Kr | 18 (`[Ar]`) |
| Atoms using `def2-ECP` | no additional explicitly frozen orbitals |

The run manifest records both frozen electrons and backend-specific frozen
orbitals after the central convention has been translated to the chosen code.

## 9. Core--valence correction

Core--valence (CV) is an additive, energy-only L4 correction.  It is not used
for PRE0--L3 geometries or Hessians.  For a fixed geometry,

\[
\Delta E_{\mathrm{CV}} = E_{\mathrm{AE}} - E_{\mathrm{FC}}.
\]

The all-electron and frozen-core calculations must otherwise be identical.
For ground states the correction is evaluated at MP2; for closed-shell
excitation energies it is evaluated at EOM-CCSD.  The canonical CV basis map is:

| Elements | CV basis |
|---|---|
| H--He | `cc-pVTZ` companion basis; no frozen core and no intrinsic CV increment |
| Li--Be | `cc-pCVTZ` |
| B--Ne | `cc-pwCVTZ` |
| Na--Mg | `cc-pCVTZ` |
| Al--Ar | `cc-pwCVTZ` |
| K | unsupported under the current no-ECP CV protocol |
| Ca | `cc-pCVTZ` |
| Sc--Zn | `cc-pwCVTZ` |
| Ga--Kr | unsupported under the current no-ECP CV protocol |
| Any element represented by an ECP | complete molecular CV correction disabled |

Unsupported CV does not invalidate the valence result.  It prevents the result
from being labelled as the complete L4+CV composite.  The same is true when
any ECP is present: MATRIX retains the valence result and records CV as
system-level unsupported, rather than constructing a partial correction.

## 10. CBS correction

CBS is applied only at L4 and only as an a posteriori energy correction.  It is
not used to define a geometry, gradient, optimization Hessian or vibrational
Hessian.

### 10.1 Ground states

Using `def2-TZVPP` and `def2-QZVPP`, the MP2 correlation energy is extrapolated
with an inverse-cubic cardinal formula while the HF contribution is taken from
QZ:

\[
E_{\mathrm{MP2}}^{\mathrm{CBS}} = E_{\mathrm{HF}}^{\mathrm{QZ}}
+ \frac{4^3 E_{\mathrm{corr}}^{\mathrm{MP2,QZ}}
- 3^3 E_{\mathrm{corr}}^{\mathrm{MP2,TZ}}}{4^3-3^3}.
\]

The canonical L4 composite ground-state energy is

\[
E_{\mathrm{L4,final}} = E_{\mathrm{CCSD(T)}}^{\mathrm{TZVPP}}
+ \left(E_{\mathrm{MP2}}^{\mathrm{CBS}}
- E_{\mathrm{MP2}}^{\mathrm{TZVPP}}\right)
+ \Delta E_{\mathrm{CV}}^{\mathrm{MP2}}.
\]

### 10.2 Closed-shell excited states

The EOM-CCSD excitation energy is extrapolated directly:

\[
\omega_{\mathrm{EOM}}^{\mathrm{CBS}} =
\frac{4^3\omega_{\mathrm{EOM}}^{\mathrm{QZ}}
-3^3\omega_{\mathrm{EOM}}^{\mathrm{TZ}}}{4^3-3^3}.
\]

The canonical L4 excitation energy is

\[
\omega_{\mathrm{L4,final}} = \omega_{\mathrm{CC3}}^{\mathrm{TZVPP}}
+ \left(\omega_{\mathrm{EOM}}^{\mathrm{CBS}}
-\omega_{\mathrm{EOM}}^{\mathrm{TZVPP}}\right)
+ \Delta\omega_{\mathrm{CV}}^{\mathrm{EOM}}.
\]

L4 open-shell excited states remain unsupported, so this expression applies
only to validated closed-shell-reference excited states.

The inverse-cubic exponent is the approved initial Karlsruhe extrapolation
convention, but it remains subject to a dedicated sensitivity test because
the `def2-TZVPP`/`def2-QZVPP` pair is not formally correlation consistent.  A
change of exponent requires a new manifest version and explicit approval.

## 11. Basis-set superposition error

Ground-state intermolecular L4 energy calculations use half-counterpoise at
both TZ and QZ.  Excited-state intermolecular counterpoise is initially
unsupported because fragment-state identity and ghost-basis state following
require a separate scientific contract.

For each basis cardinal number `X`, MATRIX retains all three quantities:

\[
\Delta E_{\mathrm{half\mbox{-}CP}}^X =
\frac{\Delta E_{\mathrm{raw}}^X + \Delta E_{\mathrm{full\mbox{-}CP}}^X}{2}.
\]

Raw, full-CP and half-CP sequences are extrapolated independently with the
same CBS convention.  The canonical reported interaction value is half-CP,
while raw and full-CP remain mandatory audit outputs.  Fragment definitions,
charges, multiplicities, ghost functions and the common complex geometry must
be recorded.  BSSE is an L4 energy correction, not an automatic
counterpoise-corrected optimization.

For each branch `b` in `{raw, full-CP, half-CP}`, MATRIX constructs a complete
and internally consistent composite interaction energy,

\[
\Delta E_{\mathrm{L4},b} =
\Delta E_{\mathrm{CCSD(T)},b}^{\mathrm{TZVPP}}
+ \left(\Delta E_{\mathrm{MP2},b}^{\mathrm{CBS}}
- \Delta E_{\mathrm{MP2},b}^{\mathrm{TZVPP}}\right)
+ \Delta E_{\mathrm{CV},b},
\]

when CV is supported.  Components from different counterpoise branches must
never be mixed.  The same componentwise rule applies to FL4 and PL4 while
retaining their profile labels.

## 12. Integral and correlation accelerators

Resolution of the identity, density fitting and Cholesky decomposition are
allowed when they reproduce the declared canonical method within validated
tolerances.  The exact auxiliary basis, decomposition threshold and backend
implementation are part of provenance.

FNO and PNO approximations remain excluded from canonical L4 but are now
defined as the explicit `FL4` and `PL4` lateral profiles.  They must never
activate automatically in L0--L4.

The initial FL4 truncation threshold is an FNO occupation threshold of
`1.0e-6`, including the standard full-space MP2 correction for discarded
virtual correlation.  It remains provisional until compared with `1.0e-5`,
`1.0e-7` and canonical L4.  A standard frozen-orbital CCSD(T) gradient is not
automatically a complete FNO gradient: the response of the MP2 natural-orbital
construction and truncation must be present and verified.

At a fixed geometry, basis, reference and frozen-core definition, the FL4
valence energy is defined explicitly as

\[
E_{\mathrm{FL4}} = E_{\mathrm{FNO\mbox{-}CCSD(T)}}
 + E_{\mathrm{MP2}}^{\mathrm{full}}
 - E_{\mathrm{MP2}}^{\mathrm{FNO}}.
\]

The two MP2 terms must use the same natural-orbital construction and truncation
as the FNO coupled-cluster calculation.  A backend result that does not expose
these three auditable components does not satisfy the FL4 profile.

The initial PL4 profile uses TightPNO and iterative triples.  Every PNO domain,
pair, natural-orbital and triples threshold must be explicit in the resolved
manifest.  The ORCA and Psi4 DLPNO implementations are not presumed
numerically interchangeable.  ORCA is the profile-defining backend until a
cross-implementation calibration establishes an approved mapping.

DL2 must likewise resolve the exact D4 parameter-set version, integration
grids, auxiliary bases, RI/COSX settings, frozen-core convention and relaxed
double-hybrid response.  The method label alone is not a complete executable
profile.

## 13. Backend policy

The preferred execution ecosystem is:

- xTB for PRE0 and inexpensive LINK validation;
- PySCF as the primary general backend for closed-shell L0--L2 and L4
  ground-state work, subject to exact reference and derivative validation;
- eT as the primary specialist backend for all-electron closed-shell CCSD,
  EOM-CCSD and CC3 work; its current MATRIX contract does not provide an
  analytic frozen-core EOM-CCSD gradient;
- ORCA as the defining backend for DL2 and PL4 and otherwise as an optional
  free fallback when a required capability is absent elsewhere;
- PySCF as the candidate defining backend for FL4, pending explicit
  FNO-CCSD(T) energy and response-gradient certification;
- Psi4 for selected combinations whose exact reference, method and derivative
  semantics have been verified, with ROHF-MP2 and ROHF-CCSD treated as explicit
  certification candidates for restricted-open L2 and L3.

Gaussian, Molpro, CFOUR and MRCC are not part of this hierarchy.  In
particular, MRCC is excluded because the protocol must be portable to macOS
ARM64.  No result may become machine-dependent merely because a different
backend happens to be installed.

Backend selection is capability-based.  The capability key must include at
least method, basis, charge, multiplicity, reference type, electronic-state
model, frozen-core policy, ECP, energy/gradient availability, state-vector
availability, accelerator and platform.  Program name alone is insufficient.

Current public documentation establishes FNO-CCSD(T) energies in Psi4 and
FNO-CCSD construction in PySCF, but it does not certify a complete FNO response
gradient for the intended FL4 workflow.  ORCA documents analytic gradients for
double-hybrid DFT and numerical gradients for DLPNO-CCSD(T).  Psi4 documents
DLPNO-CCSD(T) energy for closed-shell RHF systems and currently performs that
method without molecular point-group symmetry.  These observations define the
initial fail-closed derivative policy; they do not replace the tests below.

## 14. Geometry and Hessian initialization

### 14.1 Initial structure ownership

- ORACLE detects and projects every initial geometry onto its accepted point
  group before any seed-Hessian evaluation.  This is mandatory for credible
  XYZ input as well as generated or noncredible structures.
- A credible XYZ bypasses structural preoptimization, but it does not bypass
  ORACLE symmetry projection.  The pre- and post-projection geometries and
  displacement norm are retained in provenance.
- A SMILES-derived or explicitly noncredible structure follows
  `SWITCH -> ORACLE -> ARCHITECT`: SWITCH supplies connectivity and a crude
  structure, ORACLE assigns topology and symmetry, and ARCHITECT improves the
  geometry using GFN-FF, or UFF when xTB is unavailable.  ORACLE then
  reanalyses and symmetrizes the ARCHITECT result before SMITH or LINK starts.
  ZAFF will replace this structural layer without changing the ownership
  sequence when it becomes available.
- Invalid geometries fail before any electronic-structure call.

### 14.2 Adaptive lower-level ladder

The seed is the best less-expensive level below the target, following the
ordered chain

`Almloef -> PRE0 -> L0 -> L1 -> L2 -> L3 -> L4`.

The Almlöf model is tried first for a GFN2-xTB target.  For an ab initio target,
GFN2-xTB is the minimum preferred preparation layer; HF/STO-3G is the fallback
when xTB is unavailable and the target is above L0.  For an L0 target without
xTB, Almlöf or UFF supplies the lower-cost seed; HF/STO-3G must not be described
as a lower level of itself.  A separately requested exact L0 Hessian at the
initial geometry remains permissible and is labelled as a target-level
Hessian.  A higher target normally uses the immediately lower validated rung,
but the lower stages remain available when the input geometry needs progressive
repair.

Geometry and Hessian need not originate from the same PES.  What is mandatory
is that the Hessian be evaluated at the actual seed geometry and pass the
general structural audit.  If it fails, MATRIX must either improve the
geometry at the current lower level or escalate the Hessian provider.  It may
not patch the molecule.

### 14.3 Seed-Hessian audit

Before optimization, the candidate Hessian is transformed into the frozen
SONIC basis and checked for:

- dimensionality, finiteness and symmetry;
- translational/rotational null-space removal;
- point-group block structure;
- expected minimum or transition-state inertia;
- physically meaningful curvatures and bounded condition number;
- consistency between Cartesian, mass-weighted modal and SONIC
  representations;
- stability under the declared metric and trust-region conditioning; and
- preservation of physically meaningful couplings.

A minimum candidate is not finally validated until the complete target-level
or approved lower-level physical Hessian has no negative vibrational mode in
the full symmetry-blocked space.  A non-totally-symmetric negative mode marks
the result as a symmetry-constrained stationary point.  MATRIX reports it and
requires explicit approval for a symmetry-lowered rerun; it never lowers the
symmetry automatically.  A transition state analogously requires exactly one
negative mode with the approved reaction-mode overlap.

The linear initial-guess transformation may neglect the curvilinear `B'` term.
The exact final physical Hessian transformation includes `B'`.  Soft/stiff
metadata may control scaling and diagnostics, but physical seed and secant
couplings are not deleted merely because they cross a soft/stiff label.

## 15. Symmetry and SONIC contract

1. ORACLE detects and symmetrizes the initial geometry.
2. SMITH constructs the active nonredundant, locally defined and globally
   symmetrized SONIC coordinates.
3. Every analytic Cartesian gradient is group-averaged before projection to
   SONIC.
4. Every numerical-gradient displacement is prepared and projected using the
   symmetry retained at that point.  If a displacement lowers the parent
   symmetry, the valid reduced group is used.
5. The parent group is reused only while the current geometry satisfies it.
6. Symmetry is enforced for every QM backend and cannot be disabled by a
   backend profile.
7. Final `G` and `F` matrices are symmetry-blocked; couplings between distinct
   irreducible representations are zero by symmetry.
8. Minimum optimization uses the totally symmetric active space.  Transition
   states additionally retain and follow the reaction mode even when it is not
   totally symmetric.

For intermolecular systems both pseudobonds and exponential mapping remain
selectable.  Hydrogen-bonded optimizations use pseudobonds as the preferred
representation when validated; exponential mapping remains the more general,
continuous representation and is preferred for PES exploration.  Ordinary
intramolecular hydrogen bonds are not promoted to SONIC pseudobonds because
they create extra cycles.  A symmetric or nearly symmetric shared proton is a
specific topology class, detected generally by ORACLE, for which both donor
contacts are retained.  These are topology rules, not molecule-specific
exceptions.

## 16. Frozen LINK optimization protocol

The new QM ladder must call the existing frozen LINK optimizer contract rather
than creating per-level optimizer variants.  The relevant invariants are:

- active nonredundant SONIC variables and the complete physical Wilson metric;
- restricted-step RFO for ordinary steps;
- damped BFGS for minima and the established MSP/Bofill transition-state
  update near stationary points;
- a safeguarded Cartesian-RMS trust region applied through the nonlinear
  SONIC backtransform;
- one QM trial per ordinary optimizer iteration;
- analytic trials request energy and gradient together and reuse both when
  accepted;
- far from a minimum, one full-metric Cauchy trial is used only when both the
  projected force and unrestricted proposed displacement exceed the frozen
  criteria; no line search is used;
- controlled GDIIS for minima starting at optimizer iteration 5, retaining only
  a stable accepted-point suffix (history 6, maximum condition number
  `1.0e4`, maximum coefficient magnitude `2.0`);
- a rejected trial contracts the trust region and creates a new model step in
  the next iteration; there is no in-cycle geometric backtracking; and
- convergence uses the five frozen Gaussian-normal criteria from two
  consecutive accepted, evaluated geometries.

Any future optimizer change requires a new optimizer-manifest version and is
outside the implementation of this QM ladder.

## 17. Analytic and numerical gradients

Analytic gradients are used when the exact requested method/reference/state
combination has a validated implementation.  Otherwise LINK may use an
energy-only backend and construct numerical gradients in SONIC, provided the
requested level is explicitly permitted in numerical mode.

The frozen energy-only protocol is:

- initial one-sided differences;
- coordinate-family-, curvature- and energy-noise-adaptive displacement;
- independent displaced energies evaluated in parallel;
- irreversible switch to two-sided differences when the maximum absolute
  coordinate gradient reaches `7.0e-4` hartree per protocol coordinate;
- the switch applies from the next iteration;
- final two-sided verification;
- disagreement between one- and two-sided gradients does not revoke an
  already detected convergence, but optimization continues in two-sided mode;
- after disagreement, the Hessian diagonal is rebuilt from two-sided energy
  second differences, off-diagonal elements are reset to zero and history is
  restarted at the verified point; and
- after agreement, new diagonals replace the previous ones, off-diagonal terms
  are scaled by geometric diagonal ratios, and a final step is required.

The numerical-gradient algorithm is identical for all backends.

## 18. Modal Hessians

Target-level Hessians are obtained by central finite differences of analytic
Cartesian gradients along a frozen lower-level normal-mode basis evaluated at
the same central geometry.

1. Lower-level Cartesian modes are mass weighted, orthonormal,
   nonredundant and symmetry adapted.
2. The complete vibrational space is retained: `3N-6` modes for nonlinear
   molecules and `3N-5` for linear molecules.
3. The lower-level modes are frozen for the full target-level displacement
   set.
4. Each displaced target gradient is projected onto all lower-level modes.
   Therefore the complete modal Hessian, including off-diagonal couplings, is
   recovered.
5. The final matrix is symmetrized numerically and then symmetry blocked.
6. A symmetry operation may reconstruct the opposite displacement only when
   the established modal-parity test passes unambiguously.
7. CC3 is the exception: until an analytic CC3 gradient is verified, no CC3
   Hessian is claimed.  L4 closed-shell excited-state work uses the L3
   EOM-CCSD Hessian and numerical LINK gradients for CC3 geometry work when
   requested.
8. FL4 and PL4 initially use the L3 Hessian.  A target-level FL4 or PL4 modal
   Hessian is not claimed while the corresponding complete analytic gradient
   remains uncertified.  LINK may still optimize their energy surfaces with
   the frozen numerical-gradient protocol.

### 18.1 Provisional modal displacement parameters

These are initial values for calibration, not frozen production constants:

- coordinate unit: `sqrt(amu) * bohr`;
- target modal energy change: `1.0e-4 Eh`;
- curvature floor in the adaptive formula: to be selected from the calibration
  set rather than guessed;
- minimum modal step: `0.02 sqrt(amu) * bohr`;
- maximum modal step: `0.20 sqrt(amu) * bohr`;
- maximum Cartesian displacement of any atom: `0.04 angstrom`;
- imaginary modes use the absolute curvature to choose the step;
- compare `h` with `h/2`; target column change `<= 2%`, warning range `2--5%`,
  and one further halving above `5%`;
- fail closed if no finite-difference plateau is found; and
- target global antisymmetric residual
  `||H-H^T||_F / ||H||_F <= 1.0e-3`, with `5.0e-3` as the largest provisional
  warning-only value.

Before applying the maximum-atom Cartesian cap, each modal displacement is
computed as

\[
h_k = \operatorname{clip}\!\left(
\sqrt{\frac{2\,\Delta E_{\mathrm{mode}}}
{\max(|\kappa_k|,\kappa_{\min})}},
h_{\min},h_{\max}\right).
\]

Imaginary modes use `|kappa_k|`; the mode normalization, curvature source,
curvature floor and any cap-induced reduction are mandatory provenance.

The existing modal parity tolerances (`1.0e-7` acceptance and `1.0e-4`
ambiguity boundary) remain unchanged during the calibration campaign.

## 19. Excited-state following

APOC owns electronic-state identity.  Energy order is diagnostic only and
never selects a state.

The agreed initial parameters are:

| Control | Value |
|---|---:|
| minimum accepted normalized overlap | 0.70 |
| warning below overlap | 0.85 |
| minimum assignment margin | 0.05 |
| initial number of roots | `max(6, target_root + 3)` |
| root-space increment | 2 |
| maximum number of roots | `max(12, target_root + 7)` |
| maximum displacement halvings | 3 |

State identity uses normalized, phase-insensitive transition-density overlap
in the cross-geometry AO metric and a global one-to-one maximum-overlap
assignment.  Candidates must satisfy spin and parent-irrep-to-reduced-group
compatibility.  Each `+h` and `-h` derivative point is matched independently
to the central state, and its phase is aligned to the reference.

Insufficient overlap or an ambiguous assignment first expands the root space
and then reduces the displacement.  Persistent failure is fatal.  A
near-degenerate manifold must not be reduced to an arbitrary single-state
choice; a future multistate/subspace protocol would require a separate design
and manifest.

Strict state following is mandatory for optimization and derivative points.
Diagnostic acceptance of a poor assignment is not sufficient for a numerical
gradient or Hessian.

## 20. L4-family composite outputs

The canonical output distinguishes rather than conflates:

- valence L4 energy at `def2-TZVPP`;
- raw TZ/QZ data;
- full-CP TZ/QZ data for intermolecular systems;
- half-CP TZ/QZ data for intermolecular systems;
- CBS correction;
- CV correction, when supported;
- final composite energy or excitation energy;
- geometry and Hessian levels, which may be lower than the final composite
  energy level; and
- every approximation used for integrals or correlation.

No output receives the complete canonical L4 composite label if a mandatory
component is unsupported, failed or absent.  FL4 and PL4 outputs use the same
component decomposition but retain their approximation label even when all
corrections are present.

## 21. Required provenance

Every stage and every displaced point must record:

- geometry hash and parent geometry hash;
- charge, multiplicity and electronic-state identifier;
- method, basis, reference and state model;
- frozen-core electron/orbital map;
- ECP and auxiliary basis assignments;
- dispersion parameters and ATM status;
- backend name, version, executable and platform architecture;
- external library versions for integral engines, LibXC, D3/D4 and any
  accelerator used;
- SCF, correlation, integration-grid and decomposition thresholds;
- threads, memory and displaced-point concurrency;
- analytic or numerical derivative mode;
- ORACLE symmetry group, reduced group and projection diagnostics;
- SMITH SONIC definition hash and mode-basis hash;
- LINK optimizer-protocol version and hash;
- APOC state fingerprint, overlap, margin and selected root;
- number of optimizer iterations, accepted and rejected trials, energies,
  gradients and displaced points;
- CBS, CV and BSSE components separately; and
- hashes of all scientific and machine manifests.

## 22. Remaining implementation work

The following work is required before scientific production calculations.

### I1. Versioned scientific-ladder manifest

Create a new manifest for PRE0/L0--L4 and the explicit DL2/FL4/PL4 profiles.
Do not mutate the frozen initialization v1.1 manifest or reinterpret legacy
L0/L1 data.  Encode ground/excited and closed/open-shell variants, bases,
corrections, profile thresholds, unsupported combinations and provenance
requirements.

### I2. Capability registry

Extend MATRIX-QM so capabilities are resolved by the full scientific key,
including reference and derivative semantics.  Backend and platform
availability must be data, not hard-coded routing.

### I3. Central element policy

Implement one authoritative frozen-core, CV-basis and ECP resolver.  Generate
backend-specific orbital lists from the central electron convention and verify
them before submission.  Enforce the system-level prohibition of CV whenever
an ECP is present and assign the H/He companion basis for molecular CV jobs.

### I4. Adaptive preparation ladder

Replace the current two-class initialization routing with the agreed adaptive
Almlöf/PRE0/L0--L4 ladder and general Hessian audit.  Preserve the current
geometry-quality and ownership boundaries.

### I5. Modal Hessian generalization

Reuse the existing LINK modal-Hessian implementation, add linear-molecule
dimension handling, adaptive per-mode steps, convergence diagnostics and
strict state following.  Do not create a second Hessian engine.

### I6. Strict APOC derivative contract

Change derivative-point state following from diagnostic continuation to the
agreed root-expansion/step-reduction/fail-closed procedure.  Reuse the existing
transition-density overlap and global assignment implementation.

### I7. Backend adapters

Add only the missing method/reference/basis mappings.  Every adapter must
return standardized energy, gradient, state and provenance records and must
leave the external QM code untouched.

### I8. KEYMAKER integration

Remove hard-coded selection of the old geometry L0/L1 from this new workflow.
KEYMAKER must call the same canonical resolver and LINK entry point as the CLI.
Legacy calibrated workflows remain separately selectable under their existing
names.

### I9. Composite-energy assembly

Implement CBS, CV and half-CP assembly as transparent post-processing of
retained components.  Every formula must be unit-tested independently of a QM
backend.

### I10. Documentation and minimal distribution

Update the CLI manual and the future LINK minimal package only after the
scientific and portability tests below pass.  Installation must ask for the
available QM executables and verify capabilities instead of assuming paths.

### I11. Reduced-cost profile adapters

Implement DL2, FL4 and PL4 only through the common MATRIX-QM/LINK boundary.
DL2 must expose its relaxed double-hybrid analytic gradient.  FL4 and PL4 begin
as energy-only profiles.  No profile may fork, duplicate or retune the LINK
optimizer.  The complete FNO/PNO truncation definition and correction terms
must be returned as standardized provenance.

## 23. Remaining validation tests

### T1. Manifest and governance tests

- Validate schemas, versioning and hashes.
- Prove that a frozen manifest cannot be overridden at runtime.
- Prove that CLI and KEYMAKER generate identical resolved run manifests.
- Prove that legacy double-hybrid and calibrated L0/L1 workflows are unchanged.
- Reject molecule- and backend-specific optimizer switches.

### T2. Basis, ECP and frozen-core tests

- Cover every element class in the central frozen-core map.
- Verify translated frozen orbital counts in PySCF, eT, ORCA and Psi4 where
  relevant.
- Verify `def2-ECP` assignment and the system-level prohibition of CV whenever
  any ECP is present.
- Verify BSE retrieval, hashes, caching and G94 output for eT.
- Verify fail-closed behavior for unsupported CV elements and absent bases.

### T3. Backend capability certification

For every enabled rung, certify energy and gradient semantics with a small
closed-shell molecule, an open-shell molecule where applicable, and an excited
state where applicable.  Required special checks include:

- ROHF, ROKS/RO-PBE0, ROMP2 and ROCCSD are genuinely restricted-open-shell;
- UCCSD(T) analytic gradients and the L3-to-L4 orbital/reference hand-off;
- EOM-CCSD frozen-core gradients and state-vector export;
- CC3 total and excitation energies, with numerical gradients only;
- SF-TDA at L0;
- relaxed revDSD-PBEP86-D4 gradients for DL2;
- FNO-CCSD(T) energy semantics and discarded-space MP2 correction for FL4;
- DLPNO-CCSD(T1)/TightPNO energy semantics for PL4; and
- identical physical quantities and signs across equivalent backends.

Any uncertified combination remains unsupported.

### T4. D3(BJ)-ATM parity

- Compare the explicit shared correction with every accepted native backend.
- Test energies and gradients on covalent, dispersion-bound and hydrogen-bonded
  systems.
- Require identical `s6`, `s8`, `a1`, `a2`, `s9`, damping exponent, cutoffs and
  ATM convention.
- Detect and reject double application of dispersion.

### T5. Adaptive geometry/Hessian preparation

Use credible XYZ structures, deliberately distorted structures and
SMILES-derived structures.  Include flexible molecules, sugars, rings,
hydrogen bonds, a metal complex, a noncovalent complex, an open-shell system
and a transition state.  Verify:

- every geometry is ORACLE-symmetrized before seed evaluation;
- credible geometries undergo no structural preoptimization beyond the
  recorded symmetry projection;
- noncredible geometries follow SWITCH/ORACLE/ARCHITECT;
- a valid Almlöf Hessian is accepted for GFN2-xTB;
- a structurally invalid lower-level Hessian triggers general escalation;
- the immediately lower accurate rung is used when required;
- no molecule-specific decision appears in traces; and
- geometry/Hessian provenance is complete.

### T6. Modal finite-difference calibration

For stiff, soft, torsional, ring-puckering, intermolecular, metallic, imaginary
and excited-state modes, evaluate at least `h/2`, `h` and `2h`.  Determine the
curvature floor and confirm or revise the provisional step bounds using:

- modal-column convergence;
- symmetry residuals;
- Hessian antisymmetry;
- frequency changes;
- negative-mode count and reaction-mode overlap for transition states;
- electronic-state continuity; and
- total computational cost.

The selected values become frozen only after this campaign.

### T7. Analytic-gradient optimization regression

Rerun a representative subset of the established xTB campaign first, because
xTB provides inexpensive QM gradients and exposes optimizer regressions.  The
set must span small rigid molecules, glycine, a sugar, a flexible drug or
hormone, rings, a metal complex, noncovalent systems, radicals and proton-
transfer transition states.

For each case record initial geometry, initial Hessian, backend, iterations,
accepted/rejected trials and final stationary-point diagnostics.  Compare
native xTB and LINK/SONIC using the same starting geometry.  A regression must
be analyzed before the numerical-gradient campaign proceeds.  Verify
explicitly that controlled GDIIS is first eligible at optimizer iteration 5.

### T8. Numerical-gradient optimization regression

Repeat the accepted analytic cases with the frozen one-/two-sided LINK
protocol.  Record optimizer iterations and the exact number of energy calls.
Verify:

- adaptive steps by coordinate family and energy noise;
- parallel displaced-point execution;
- irreversible switching at `7.0e-4` from the next iteration;
- final two-sided verification and both agreement branches;
- no more trial evaluations than the frozen contract permits; and
- convergence to the same stationary point as the analytic reference within
  declared geometry, energy and gradient tolerances.

### T9. Symmetry regression

Test Abelian and non-Abelian parent groups, reduced-symmetry displaced points,
open-shell states and non-totally-symmetric transition modes.  Confirm geometry
and gradient projection at every iteration and every displaced point.  No
endpoint may lose symmetry because of numerical noise.

### T10. Intermolecular-coordinate tests

For hydrogen-bonded dimers, other noncovalent dimers and one ternary complex,
compare pseudobonds and exponential mapping from identical starting
geometries.  Include a symmetric shared-proton case and an ordinary
intramolecular hydrogen bond.  Verify the topology decisions, absence of
spurious cycles, continuous exponential-map PES and optimization efficiency.

### T11. Open-shell tests

Use at least a compact radical, the C-alpha glycine radical, and a chemically
different open-shell system.  At L0--L3 compare exact restricted-open-shell
semantics across available backends.  At L4 validate UCCSD(T) gradients,
reference transfer, spin diagnostics and the absence of any silent unrestricted
fallback below L4.

### T12. Excited-state and root-following tests

Use avoided crossings, close roots, symmetry lowering and a genuinely
ambiguous manifold.  Test SF-TDA, TDA-PBE0, EOM-CCSD and CC3 as supported.
Verify root-space expansion, displacement halving, phase alignment, strict
failure, restart reproducibility and independence from energy ordering.

### T13. CBS and CV tests

- Reproduce the extrapolation formulas from stored component energies.
- Check size consistency and units.
- Compare finite-basis and CBS increments for chemically distinct systems.
- Validate each CV basis class, including Li/Be and Na/Mg.
- Verify the complete system-level CV prohibition when any ECP is present and
  fail any attempted partial CV construction.
- Verify the `cc-pVTZ` H/He companion basis in mixed-element CV calculations.
- Check that CBS/CV corrections never alter geometry or Hessian metadata.
- Quantify sensitivity of the Karlsruhe TZ/QZ increment to the approved
  inverse-cubic extrapolation and plausible alternative exponents.

### T14. BSSE tests

Use hydrogen-bonded, dispersion-bound and mixed complexes.  At both TZ and QZ,
validate fragment/ghost construction and retain raw, full-CP and half-CP data.
Extrapolate all three sequences independently and verify the reported canonical
half-CP value.  Verify complete componentwise raw/full-CP/half-CP composite
assembly and reject mixed-branch components.  Excited-state counterpoise must
remain unsupported in this initial schema.

### T15. RI, density-fitting and Cholesky tests

For each accepted accelerator and rung, compare energies and gradients against
the unapproximated reference.  Select tolerances from observed effects on
geometry, modal Hessians and composite increments, not from backend defaults.
Record auxiliary bases and decomposition thresholds.  FNO and PNO truncation
are tested separately below and are not classified as integral accelerators.

### T16. Cross-backend workflow demonstration

After xTB regression, use only a small number of representative calculations
with eT, PySCF and ORCA.  The purpose is not to defeat every native optimizer;
it is to demonstrate that LINK supplies the same SONIC and numerical-gradient
workflow across programs, enables composite sequences spanning multiple
programs, and removes the need for program-specific user input.  Compare a
native optimizer, or geomeTRIC for PySCF, with LINK/SONIC analytic and numerical
gradients from the same initial geometry.

### T17. Portability and reproducibility

Run identical manifests on the laptop, MAC-STUDIO and a Linux host when
available.  Compare resolved capabilities, inputs, accepted geometries,
energies and hashes within defined numerical tolerances.  Confirm that a
missing backend produces an explicit unsupported result or authorized remote
routing, never a method substitution.

### T18. Performance and scheduling

Measure wall time, CPU time, memory, number of backend calls and parallel
efficiency for modal Hessians and numerical gradients.  Determine safe default
point concurrency separately from scientific settings.  Scheduling may depend
on machine resources; scientific stencils and algorithms may not.

### T19. DL2 certification

- Compare revDSD-PBEP86-D4/def2-TZVP analytic gradients with central
  finite differences of the identical energy expression.
- Verify that D4, RIJCOSX, RI-MP2, auxiliary bases, frozen core and relaxed MP2
  response are included exactly once.
- Compare ORCA-native and LINK/SONIC analytic optimizations from identical
  geometries.
- Test covalent, flexible, noncovalent and transition-state cases.
- Keep open-shell and excited-state DL2 unsupported until separate derivative
  certification exists.
- Prove that all historical double-hybrid profiles and data remain unchanged.

### T20. FL4 certification

- Confirm the exact PySCF construction of FNO-CCSD(T), including the MP2
  natural virtuals, semicanonicalization, frozen-core interaction, perturbative
  triples and full-space MP2 correction.
- Compare occupation thresholds `1.0e-5`, `1.0e-6` and `1.0e-7` against
  canonical L4 for equilibrium structures, reaction energies, noncovalent
  interactions and transition states.
- Audit any available analytic gradient for all FNO orbital-response and
  truncation-response terms.  Compare it with tightly converged central
  differences over several step sizes.
- Until that audit passes, use only LINK numerical gradients and the L3
  Hessian; do not label a generic frozen-orbital gradient as FNO analytic.
- Compare PySCF and Psi4 energies without assuming that their FNO definitions
  are interchangeable.

### T21. PL4 certification

- Use ORCA `DLPNO-CCSD(T1)` with an explicit complete TightPNO threshold set.
- Compare NormalPNO, TightPNO and a tighter reference setting against canonical
  L4 on small and medium systems, including noncovalent and transition-state
  cases.
- Quantify separately pair truncation, PNO truncation and triples errors.
- Validate LINK numerical gradients against central Cartesian or modal energy
  differences and retain the L3 Hessian.
- Compare ORCA and Psi4 DLPNO energies only through explicitly mapped threshold
  sets; do not give them one shared PL4 label unless the calibration passes.
- Test half-counterpoise and CBS components with identical fragment and
  truncation definitions.

### T22. Reduced-cost composite consistency

Apply the same L4 CBS, CV and half-counterpoise formulas to canonical L4, FL4
and PL4 component streams.  Confirm that the output always retains its base
label and reports canonical-truncation, basis, CV and BSSE contributions
separately.  No FL4 or PL4 result may be reported simply as L4.

## 24. Validation gates and execution order

Implementation and testing should proceed in this order:

1. namespace, manifests and capability model;
2. central basis/ECP/frozen-core policy;
3. closed-shell L0/L1 energy and gradient parity;
4. adaptive preparation and analytic xTB regression;
5. numerical-gradient and modal-step calibration;
6. restricted-open-shell L0--L3 and UCCSD(T) L4 certification;
7. excited-state following and CC3 numerical-gradient path;
8. CBS, CV, BSSE and accelerator validation;
9. DL2, FL4 and PL4 profile certification;
10. cross-backend demonstrations; and
11. cross-machine reproducibility and performance.

A later gate must not begin when an earlier scientific invariant is failing.
In particular, numerical-gradient campaigns do not begin until the equivalent
analytic LINK/SONIC cases reproduce the accepted behavior.

## 25. Items intentionally left provisional

Only empirically tunable numerical values remain provisional:

- the seed-Hessian structural, curvature and condition-number thresholds;
- the modal-Hessian curvature floor;
- final per-mode displacement bounds after the `h/2, h, 2h` campaign;
- the state-following overlap, margin, root-space and displacement-halving
  thresholds after the dedicated avoided-crossing campaign;
- the inverse-cubic Karlsruhe CBS exponent after its sensitivity campaign;
- production tolerances for RI, density fitting and Cholesky;
- the final FL4 FNO occupation threshold and discarded-space correction
  tolerances;
- the complete PL4 TightPNO threshold set and ORCA/Psi4 mapping tolerance;
- numerical equivalence tolerances across backends and architectures; and
- diagnostic thresholds for spin contamination.

Changing these from provisional to frozen requires dedicated results, a new
versioned scientific manifest and explicit approval.  The method ladder,
reference policy, bases, correction formulas, backend exclusions, no-patch
governance and symmetry contract are already scientific decisions rather than
tuning parameters.

## 26. External capability references

The following primary documentation supports the initial backend capability
classification.  Runtime certification remains mandatory because software
capabilities and defaults can change between versions.

- [PySCF FNOCCSD API](https://pyscf.org/pyscf_api_docs/pyscf.cc.html)
- [PySCF coupled-cluster and analytic-gradient features](https://pyscf.org/features.html)
- [PySCF coupled-cluster reference and restart documentation](https://pyscf.org/user/cc.html)
- [Psi4 FNOCC documentation](https://psi4.github.io/psi4docs/master/fnocc.html)
- [Psi4 DLPNO-CCSD(T) documentation](https://psi4.github.io/psi4docs/master/dlpnocc.html)
- [Psi4 restricted-open and coupled-cluster capability tables](https://psi4.github.io/psi4docs/master/cc.html)
- [eT coupled-cluster and geometry-optimization documentation](https://etprogram.org/cc_calculation.html)
- [ORCA double-hybrid and DLPNO-DFT documentation](https://www.faccts.de/docs/orca/6.1/manual/contents/modelchemistries/DensityFunctionalTheory.html)
- [ORCA MP2, double-hybrid and DLPNO-MP2 gradient documentation](https://www.faccts.de/docs/orca/6.1/manual/contents/modelchemistries/MP2.html)
- [ORCA numerical-gradient documentation](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/numericalgradients.html)
- [ORCA DLPNO-CCSD(T) numerical-optimization example](https://www.faccts.de/docs/orca/6.1/tutorials/prop/geoopt.html)
- [Reference implementation paper for complete analytic FNO-CC gradients](https://doi.org/10.1063/1.2902285)
- [simple-dftd3 canonical parameter database](https://github.com/dftd3/simple-dftd3/blob/main/assets/parameters.toml)
