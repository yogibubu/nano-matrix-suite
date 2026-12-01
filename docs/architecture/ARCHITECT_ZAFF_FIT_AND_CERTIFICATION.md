# General ZAFF fitting and certification procedure

This procedure specifies acquisition, term selection and certification for
ARCHITECT. Its scientific reference is the approved
`architect-zaff-hierarchy.v2` protocol. It does not change that protocol or
activate a new KeyMaker default. The requirements below also identify checks
that the current exploratory fit has not yet automated.

## 1. Freeze the problem before fitting

Record the reference geometry, atom mapping, QM method, full-precision input
files, population calculation, library revision, primitive definitions and
complete nonbonded model. The default population calculation is
PBE0/def2-SVP with CM5 charges and Mayer bond orders. A benchmark using a
different population source must say so.

Specify the intended domain: local vibrational displacements, the required
large-amplitude cycles and their transverse neighborhoods. Record maximum
allowed errors for energies, Cartesian gradients and available Hessians.
ZAFF represents whichever QM information is available: library values and
geometry, the harmonic Hessian, or additional local derivatives and scan
points. The reference reconstruction route acquires Cartesian QM Hessians
at the centre and single-coordinate displacements along nonredundant
ESALC-I coordinates supplied by SMITH. Differences determine local derivative
constraints on the redundant native ZAFF functions. Periodic/LAM scans add
the global information that these derivatives do not determine. Direct E/G
fitting is an alternative acquisition route. Neither route requires known
anharmonic frequencies. Freeze the field before TRINITY spectroscopy.

When an independently available anharmonic reference exists, compare final
transition frequencies after freezing the field. This is a spectroscopic
comparison, not an input to the fit or its term selection. Using that comparison
to redesign the fit constitutes a separately declared method-development
study, not an independent prediction test. Individual cubic or quartic differences are
diagnostics, not spectroscopic acceptance observables. An energy threshold
does not imply a force or frequency threshold; record the tolerances separately.

A Cartesian quartic field obtained by finite differences of QM Hessians is
another representation of the sampled electronic surface, not an accuracy
standard superior by construction to a fitted native ZAFF field. Different
coordinates, truncations and finite steps can give different anharmonic
frequencies. Compare them to characterize these effects; do not require ZAFF
to reproduce the Cartesian quartic spectrum as a PES acceptance condition.
PES acceptance rests on independent QM point observations, the central
harmonic constraints and the physical functional limits. A claim of improved
spectroscopic accuracy requires a separate suitable reference.

Fit in the redundant physical primitive coordinates. Overall molecular
symmetry is not imposed as a prerequisite. Preserve ORACLE topology and
torsional classifications, and use SMITH for coordinate evaluations and
derivatives. Nonredundant ESALC coordinates are used for subsequent analysis.
Bonded equilibrium parameters are fitted parameters: they need not equal the
geometrical bond lengths and angles when nonbonded forces are present.

## 2. Use one consistent residual surface

With reference geometry x*, reference QM gradient g* and the same-level QM
minimum energy E_min, the approved convention is

    E_tilde(x) = E_QM(x) - [E_QM(x*) - E_min] - g* . (x - x*)
    g_tilde(x) = g_QM(x) - g*
    H_tilde(x) = H_QM(x).

If E_min is unavailable, declare an arbitrary common energy zero. Geometries,
gradients and Hessians must first have consistent atom ordering, units and
orientation. The linear energy correction must accompany gradient subtraction;
analytic QM Hessians are not modified. Symmetrize every Hessian before use.

At every refinement step use

    residual E/G/H = corrected QM E/G/H - complete preceding ZAFF E/G/H.

Subtract electrostatics and vdW once, as components of that complete field.
Gaussian total energies already include the requested dispersion correction.
Do not add a separately printed dispersion energy. Preserve a checkpoint per
point and read full-precision energies and derivatives through LINK's readers.
Rounded scan logs can support diagnosis, but cannot certify derivatives.

Before using symmetric differences, check that the central observation and
the displaced observations have the same numerical limit. A change of the
backend symmetry treatment can create an offset amplified by division by
the squared displacement. Preserve the original E/G/H values. Use a limiting
central value in a stencil only when it is established independently from
multiple steps and checked on another displacement; record its provenance.
`paired_residual_blocks` accepts such explicit target-centre offsets without
changing the source observations or the reference constraints. They are not
fitted parameters. Never ask a smooth ZAFF field to reproduce a numerical
discontinuity between acquisition branches.

## 3. Preserve the hierarchy and its physical limits

| Level | Definition | Reference constraint |
| --- | --- | --- |
| ZAFF0 | Library field, permanent generalized inverse-power stretches, and complete nonbonded interactions | Library exploration model |
| ZAFF1 | Diagonal native field in the same forms, fixed library dissociation energies, geminal XH couplings | Stationary total field; diagonal/geminal fit |
| ZAFF2 | Native harmonic couplings added to ZAFF1 | Stationary total field and complete QM Cartesian Hessian |
| ZAFF3 | Additional diagonal and mixed native terms fitted to residual points | Same reference energy, gradient and complete Hessian as ZAFF2 |

Every level must separately have the correct asymptotes. The MM3 Morse donor
is translated once at ZAFF0 to the permanent inverse-distance stretch family;
ZAFF1--ZAFF3 refine its coefficients without changing function. Use inverse-distance
stretch variables, cosine angle variables and periodic Fourier torsions, with
the existing ZAFF bond switches. Mixed terms switch off when any defining bond
dissociates; geminal XH terms vanish on breaking either XH bond. Bond energy
approaches a finite dissociation limit, with vanishing force and curvature.
The physical separated-fragment nonbonded interactions remain present.

Changes to previous-level parameters are allowed within an explicitly recorded
parameter set. Recompute all residual targets after such a change and
recertify the preceding level. Later terms may not cancel an unphysical tail
of the earlier field. A zero value/gradient/Hessian at the reference is a local
constraint, not an asymptotic certificate.

## 4. Acquire information, not arbitrary extra points

1. Start with the reference E/G/H. Generate realizable Cartesian displacements
   from single primitives and connected primitive pairs using existing SMITH
   and LINK operations. Redundant primitive values cannot be varied as if they
   were independent; record the actual realized values.
2. Scale local displacements by the harmonic stiffness and cap geometrical
   excursions. Fix the displacement rule and energy range before fitting.
   Use both signs, and larger displacements only to test or resolve the
   anharmonic terms that the smaller displacements do not determine.
3. Scan every LAM identified from ORACLE and the declared soft-force-constant
   criterion. A low bond order is a candidate indicator, not proof of a low
   torsional barrier. Preserve the classification of rigid torsions.
   Match scans by their physical central bond and atom mapping. Distinct
   soft axes require distinct coverage: a scan of an amino rotor cannot
   replace a scan of a carboxyl rotor. Symmetry-related samples belong to
   the same training or validation group.
4. Use the minimum and the initial torsional angles 0, 60, 120 and 180 degrees
   where appropriate. Infer the remainder of a cycle only from an established
   molecular equivalence. These points determine only the Fourier components
   supported by their rank; they do not justify arbitrary Fourier order.
5. Include transverse displacements along the scan. A relaxed energy profile
   alone cannot determine torsion–SAM couplings. Use available full QM
   gradients and Hessians; constrained stationarity is not a measured QM
   gradient and must not be stored as one.

Acquire E/G or Hessians according to the declared route. The independent
ESALC-I Hessian route and the E/G-only route have different information
content and must be identified in results. A precomputed quartic field is
not required. There is no universal promise
that single and pair points identify every higher mixed coefficient.

## 5. Separate fitting, model selection and certification

Assign geometries to training, selection validation and final certification
sets before fitting. Keep geometrically related samples together when
splitting data; in particular, a symmetry-equivalent point is not independent.
Include both scan and transverse configurations in validation/certification.

Training determines coefficients. Selection validation determines term set and
allowed Fourier order. The final set is opened only after freezing the model.
If a final failure guides another fit, those points become development data;
the next certification must explicitly account for that reuse. Existing
glycine points repeatedly inspected during development are validation data,
not a blind final test.

When a representation is compared with a polynomial, Fourier or
elementwise-Hessian control, the comparison MUST declare the information and
support held fixed. A restricted Fourier or Morse control with fewer scan
points or fewer local derivatives is a flexibility control, not a matched-data
accuracy ranking. A matched control uses the same central jet, the same scan
points and the same parameter budget; its residual is then reported separately
from the closure residual of the native ZAFF field. Likewise, a control that
fits Hessian elements must state whether the target is mass weighted and
whether couplings were allowed. These conventions prevent a closure result
from being presented as a prediction or as a head-to-head execution of an
external program.

For multilevel examples, the electronic method, basis, charge record and
derivative acquisition route MUST be recorded for every level. A sequence
that changes the electronic surface is an implementation/application sequence,
not a monotonic accuracy curve on one surface; cross-surface results are
reported as such.

## 6. Select a stable, small set of terms

Use two explicitly separated selection stages. The **a-priori chemical
catalog** is frozen before the anharmonic fit. It uses only the ORACLE bond
topology, ZAFF primitive types and supports, local harmonic scales, and the
declared LAM classifications. Diagonal terms are always admitted. A mixed
term is admitted when its primitives form a connected shared-atom synthon;
strongly separated local scales are rejected, while geminal XH and local
torsional families retain their dedicated physical exceptions. No cubic or
quartic derivative, VPT2 constant, matrix-x element, or final frequency may
enter this stage. `select_zaff_apriori_couplings` implements this contract and
records every rejection by cause.

Construct that catalog starting with diagonal refinements and connected
pairs. Include periodic torsion–SAM terms when a LAM is present. Expand to
larger connected supports only when residuals and data rank require them. Do
not select by molecule name or fixed mode indices. A policy may admit adjacent
synthons through an explicit topological gap, but the production default
requires direct atom sharing and does not impose a separate atom-diameter
cutoff. This avoids rejecting an extended coordinate that still belongs to a
single local synthon.

After fitting and freezing this catalog, an optional **a-posteriori spectral
compression** may rank terms by their contributions to modal cubic,
semidiagonal quartic, and matrix-x quantities. It is a compression of an
already defined field, not the definition of the chemical model. Every
deletion is followed by a constrained refit and by the complete E/G/H, scan,
periodicity, asymptotic, DVR, and frequency certification. Report the a-priori
and a-posteriori reductions separately so that transferability is not inferred
from a spectroscopic deletion.

For coefficients c, stack energy, gradient and available Hessian rows in A
and their complete-field residuals in b. Normalize each row by its declared
physical tolerance and balance the three data types so that merely supplying
more gradient components does not silently redefine the fitting objective.

Enforce the reference constraints C c = d explicitly. Solve in the feasible
space c = c0 + N z, where C c0 = d and C N = 0, using rank-revealing QR or SVD.
Reject an inconsistent constraint system. Constraints are not high-weight
pseudo-observations. Re-evaluate them with the full Cartesian field after fit.

Normalize columns and identify indistinguishable combinations on the training
data before selection. Redundancy of the primitive coordinates makes raw
coefficient magnitude an unsuitable measure of importance. Select terms by
their effect on the weighted E/G/H residuals, retaining physical groups where
required by periodicity or equivalence. Reject ill-conditioned additions and
try the other candidates; do not terminate because one proposed column is bad.

Choose the smallest *tested* support meeting all selection thresholds. Reduce
it by deleting a term or required group, refitting the remaining coefficients
under the same constraints, and repeating the validation checks. Keep a
deletion only if every gate still passes. This gives a reproducible reduced
model; it is not a proof of the globally sparsest possible representation.

The E/G-only implementation is `native_refinement_catalog` together with
`fit_native_point_observations`. The catalog uses connected primitive supports
and the existing declared soft torsional axes. Unit-coefficient designs and
the production field share the same native functions, bond switches and
Cartesian gradient transformation. Incremental QR with reorthogonalization
updates the selected basis. Training and selection-validation maximum energy
and gradient errors are checked separately; failure returns an unaccepted
model and its actual errors.

When the preceding periodic field must be refitted,
`periodic_reference_freedom` replaces its declared torsional terms in the
null space of the central Cartesian gradient/Hessian constraints. This
preserves the central derivatives while allowing finite-amplitude E/G points
to determine the periodic continuation. Counts of selected free coefficients
are distinct from counts of physical terms after expanding that null space.
Neither procedure receives anharmonic frequencies or displaced QM Hessians.

## 7. Resolve failed fits with a finite decision procedure

Before requesting new QM points, distinguish:

- inconsistent data or residual conventions: correct the input construction;
- underdetermined columns: remove unsupported terms or acquire information;
- adequate rank but structured residuals: enrich the functional basis;
- good scan fit but poor transverse forces: resolve the missing transverse
  dependence rather than adding more points on the same relaxed curve.

Select new points from a deterministic, physically allowed candidate pool by
their ability to distinguish poorly determined coefficient combinations, then
by coverage of regions with failed validation. Include signs and equivalences
consistently. This can use rank/information gain in the constrained design;
do not equate it to a rigorous uncertainty estimate outside the sampled
domain. Freeze the batch, resource budget and KeyMaker plan before QM launch.
New training points cannot simultaneously serve as final certification.

Set a maximum number of refinement rounds and QM points. Report `NEEDS_DATA`,
`NEEDS_BASIS` or `INVALID_INPUT` when the corresponding problem remains; do
not keep changing weights, terms and geometries until a selected plot passes.

## 8. Certify the field that will actually run

Keep three distinct routes in comparisons of anharmonic force fields:

1. finite differences of QM Hessians along normal modes;
2. fitting QM energies and gradients directly in a chosen modal representation;
3. ZAFF3 reconstructed **only from ESALC-I paths**, then represented in
   redundant physical primitives with the native functional forms and
   switches, followed by normal-mode analysis and differentiation of the
   frozen ZAFF surface.

The second route is a separate comparison and never contributes observations,
weights or selection criteria to the third. ESALC-C and ESALC-I finite
differences are not combined: their rectilinear and curvilinear truncations
define different derivative observations. The third route transforms analytic
Cartesian Hessians with the actual tangents of the ESALC-I displacement pairs
and differences them only along those same curvilinear paths. Numerically it
uses the unique Cartesian tangent-space projector, `Pi_I H Pi_I`, rather than
components in a particular ESALC-I orientation. Any orthogonal rotation within
the same ESALC-I space therefore gives identical observations, rank and term
selection. ESALC-C normal modes are never used as observations, projections,
weights or selection data.
Evaluating
ZAFF Hessians along normal modes after fitting does not turn it into route 1:
those Hessians come from the frozen ZAFF surface, not new QM calculations.
Use consistent electronic data, reference harmonic constraints and TRINITY
settings when comparing the three routes. Single-mode E/G displacements alone
do not identify all mixed coefficients needed for the second route; include
the required pair observations and check the rank. Spectroscopic differences
between routes are results of the comparison, not fitting targets.

Certification evaluates the serialized production field, with restored
nonbonded interactions, and requires:

1. reference energy convention, zero total gradient and correct total Hessian;
2. independent E/G and available H errors inside all declared tolerances;
3. analytic derivative checks against finite differences at displaced points;
4. bond/fragment separation and torsional periodicity tests for E/G/H at
   **each** ZAFF level, backed by the functional limits;
5. stable optimization near the reference and no detected spurious wells in
   the declared sampled domain;
6. harmonic analysis and requested anharmonic observables through TRINITY;
   when an independent spectrum is available, compare it after freezing the
   fit, reporting maximum differences and mode assignments, not just averages;
7. identical predictions after saving and reloading the final field.

For the anharmonic comparison, use the same TRINITY settings, resonance
criteria and treatment of large-amplitude motions for both fields. Match
mixed states by their character and polyad membership, not merely their
position in a frequency list. Report the actual transitions compared and
their maximum and mean absolute frequency differences. A comparison with
a torsion excluded is a partial SAM diagnostic until the declared LAM
treatment and its coupling to the remaining modes have been included.
Neither a small raw quartic residual nor a small energy-fit residual alone
certifies these final frequencies. Conversely, a large individual quartic
residual alone does not invalidate acceptable final frequencies.

Sampled stability checks do not prove a global absence of spurious extrema.
Distinguish certification of a PES fit from an additional comparison to a QM
quartic or experimental spectrum. If the latter data are absent, report that
coverage explicitly rather than claiming vibrational accuracy from energies.

ARCHITECT owns residuals, fitting and certification. ORACLE supplies topology
and chemical classifications; SMITH supplies coordinates and transformations;
LINK owns backend execution and constrained geometries; TRINITY evaluates the
vibrational consequences. KeyMaker records the approved protocol, settings,
input hashes and authorized calculation plan. A scientific change to the
approved reference requires a new version and explicit user approval.

## 9. Dynamics continuation of a spectroscopic ZAFF3 field

A ZAFF3 field accepted for spectroscopy can be continued to the wider domain
needed by geometry optimization and dynamics without changing its certified
local derivatives. Periodic LAM--SAM terms used for that continuation carry a
common twice continuously differentiable outer window. The window is exactly
zero over the complete spectroscopic stencil and reaches one before the first
finite-amplitude scan point. The added terms therefore contribute exactly zero
energy, gradient and Hessian at the reference and throughout the protected
stencil. Their periodic factors and all defining-bond switches remain active
outside that neighborhood, so every retained term is periodic and separately
asymptotically correct.

The dynamics support is selected only from residual QM energies and Cartesian
gradients on declared LAM and transverse samples. One ORACLE representative
fixes the phase of each flexible axis; every redundant dihedral around that
axis remains available as a response coordinate, so forces are distributed
over all terminal atoms. Columns are ranked by their dimensionless contribution
to the joint E/G fit, deleted, and refitted until the next deletion fails a hard
gate. The glycine example reduces the added support from 962 to 874 terms while
retaining maximum training errors of 0.150 cm-1 in energy and 4.718e-4 hartree
per angstrom in a gradient component. Twelve independent off-grid points,
excluded from fitting and compression, give 0.413 cm-1 and 4.387e-4 hartree per
angstrom. The protected-stencil errors are unchanged. This is a deterministic
support compression, not a spectral selection.

The production certificate then requires independent off-grid QM E/G points, a
LINK minimum optimization, a MIFUNE NVE trajectory that enters the window
transition region, and a reload check of the serialized field. In the glycine
NVE check, 500 velocity-Verlet steps of 0.1 fs at a 100 K initial temperature
reached rotor excursions of 0.169 and 0.189 rad. The endpoint energy drift was
-1.66e-9 hartree and the RMS fluctuation was 1.48e-7 hartree. LINK converged
from a perturbed geometry in nine iterations to a maximum gradient of 2.14e-5
hartree per bohr. Independent off-grid acceptance remains a separate promotion
gate rather than being inferred from mechanical stability.

The immutable KeyMaker entry is `zaff3-dynamics.v1`. ARCHITECT owns the field
fit and its numerical gates, LINK owns optimization, MIFUNE owns propagation,
and KeyMaker binds all three operations to the exact field hash and authorized
QM launch plan.
