# ARCHITECT/ZAFF force-field protocol

This document defines the single provenance-preserving protocol for building a
ZAFF field from an ORACLE molecule.  It is deliberately expressed in primitive
internal coordinates first; SONIC is a later representation of the same field.

ZAFF unifies three classes of models that are commonly treated separately:
transferable molecular-mechanics fields, accurate molecule-specific force
fields, and anharmonic spectroscopic surfaces. They are successive information
levels of one potential rather than independent parameterizations. Every level
retains its own physical asymptotes, the same van der Waals model, and Gaussian
electrostatics between every atom pair. Geometry and library information define
the transferable level; QM gradients and Hessians determine the stationary
harmonic response; additional QM points resolve the complete acquired
anharmonic field.
Increasing the QM information refines the local field without changing the
chemical identities, nonbonded baseline, or asymptotic contract.

The levels are interpreted according to the information they add.  ZAFF2 and
ZAFF3 are exact reconstruction or closure tests on the derivative space that
was actually acquired; their residuals are implementation and representation
diagnostics, not standalone predictions of an electronic-structure error.
Likewise, a retained-parameter count is called a sparsity result only when it
is smaller than the complete nonredundant matrix in the selected coordinate
space.  For example, a 24-coordinate quadratic matrix has
\(24\,25/2=300\) independent entries and a 51-coordinate matrix has
\(51\,52/2=1326\); retaining those counts removes primitive redundancy but
does not demonstrate additional sparse compression.

The general acquisition, constrained fit, term reduction and independent
certification procedure is specified in
[ARCHITECT_ZAFF_FIT_AND_CERTIFICATION.md](ARCHITECT_ZAFF_FIT_AND_CERTIFICATION.md).
It retains all approved historical references and makes
`architect-zaff-hierarchy.v6` the current reference;
the document distinguishes procedural requirements from checks not yet
automated in the exploratory implementation.

The protocol is declarative.  A stage may be skipped only when its required
input is unavailable, and every skip must be recorded in the output manifest.
No stage may silently replace a missing QM or library datum with a value from a
different accuracy level.

## Normative MUST requirements

This is a **MUST protocol**, not advisory documentation.  Every future
ARCHITECT/ZAFF field build, targeted QM refinement, and unified-LCB26 enrichment
job MUST execute the stages below or record an explicit, machine-readable skip
or block in its manifest:

- MUST use schema `matrix.architect.zaff_force_field_protocol.v1` and preserve
  the ORACLE input, geometry, primitive-coordinate, synthon and software
  provenance hashes;
- MUST apply and record the geometry-source order, `R0`/`theta0`, primitive
  basis, selected QM or empirical population provenance, synthon construction and the available
  ZAFF0/ZAFF1/ZAFF2/ZAFF3 levels;
- MUST preserve raw CM5 and complete Mayer observables when the QM route is
  used.  The no-QM route MUST instead preserve the complete ORACLE
  electronegativity/Pauling state and its explicit empirical provenance.
  H-bond, X-bond and
  every other calibrated directional response is a derived use-time operation
  and MUST NOT overwrite or replace the stored values;
- MUST declare targeted QM geometry modes and fitted-term masks, and MUST keep
  all unmasked parameters and the reference geometry frozen;
- MUST enforce overlap and attachment-context gates before promoting an
  enriched LCB26 fragment to transferable use;
- MUST run and record the acceptance diagnostics (charge conservation,
  topology/synthon identity, E/G/H, primitive/SONIC reconstruction and ring
  checks) appropriate to the realized levels;
- MUST record missing inputs as `skipped_stages`/blocking diagnostics.  Silent
  fallbacks, fabricated data, undocumented accuracy changes or silent mutation
  of a prior geometry are prohibited.
- MUST bind reusable artifacts and caches to a canonical scientific-state
  hash of input, LCB26 revision, CM5/Mayer state and PIC/SONIC/ring contracts;
  a mismatched state is a cache miss, never a warning-only reuse.

Tools that cannot satisfy a requirement MUST stop the affected stage and emit
the reason; they may continue independent stages only when the manifest makes
the dependency boundary explicit.  These requirements apply equally on
different architectures and remote machines.

## 1. Frozen ORACLE input

ORACLE imports the molecule and writes the canonical geometry/topology contract:

- `#SOURCE`, `#BASIC`, `#TOPOLOGY`, `#SYNTHONS`, `#PRIMITIVES`;
- atom ordering, charge and spin state, covalent graph, rings and ring basis;
- primitive coordinates and the primitive Wilson `B` matrix;
- provenance and hashes for every input file.

The ORACLE contract is immutable for the remainder of one field build.  Any
new geometry is a new build, never an in-place mutation.

## 2. Reference geometry decision

The geometry resolver applies this ordered policy:

1. Search the unified LCB26 library, which subsumes the former LCB25 content,
   for the largest compatible complete fragments and local atom/bond/angle
   environments. Original LCB25/LCB26 provenance is not a selection priority.
2. Rank compatible local observations by graph-exact environment and continuous
   `(CM5, Zeff_norm, Mayer)` distance; retain all selected weights and rejected
   candidates.
3. Transfer a complete compatible ring system as one block. If none exists,
   continue with the explicit local-LCB26 weighted-B fallback and mark every
   unsupported primitive for periodic ZAFF/QM validation; never use an
   electronically incompatible whole-ring candidate merely because its graph
   is similar.
4. Reconstruct the compatible redundant internal targets with the weighted
   Wilson-B pseudoinverse and require exact preservation of the SWITCH
   constitution.
5. Apply L1 to PL1 only when the input is explicitly declared L1. Apply only CV
   for explicitly declared `L2/PL2 valence only`. No automatic accuracy-level
   promotion is hidden inside initial-geometry assembly.

This first result is the preconformer, not yet `R0`. SMITH builds one frozen
SONIC definition, ORACLE supplies the preliminary population state and LINK
relaxes only soft exocyclic SONICs with the ZAFF0 seed. The resulting geometry is
`R0`, with primitive equilibrium vector `q0` and, where defined, primitive
equilibrium angles `theta0`. The manifest records LCB26 donors and fallback
tiers, frozen SONIC identity, optimizer settings, convergence gates and both
preconformer and `R0` hashes.

Existing implementation points: the unified LCB26 resolver,
`matrix_chem.accuracy_ladder`, `matrix_chem.structural_corrections`, and the
ORACLE primitive/B contract.

### Progressive unified-LCB26 enrichment

LCB26 is an evolving reference library, not a read-only geometry bucket, and
includes the former LCB25 set without a scientifically meaningful origin
distinction. Each promoted entry should be enriched in this
order:

1. register the source archive, dataset, molecule/fragment identifier and
   geometry hash;
2. run ORACLE perception and store topology, primitive coordinates and synthons;
3. calculate paired CM5 and Mayer observables for the registered geometry;
4. preserve the raw CM5 record, complete Mayer sigma/pi components and their QM
   provenance.  ARCHITECT derives the no-H-bond intrinsic baseline when it
   builds a field; the library does not freeze a correction-dependent baseline
   or response vector;
5. validate the entry against an independent calculation or a library overlap
   partner before promotion from `GEOMETRY_ONLY` to `ELECTRONICALLY_ENRICHED`.

An enriched fragment is eligible for molecular assembly only when its attachment
sites have enough geometric and electronic context.  The preferred assembly is
an overlap-constrained cover: every new fragment shares at least three
non-collinear heavy atoms with the current assembly, and each parameterized
attachment class is observed in at least two independent local contexts when
the library permits it.  A one-context attachment is allowed only as a
provisional seed and must be marked underdetermined in the manifest; it cannot
be promoted as a transferable ZAFF parameter.

The existing `matrix_fragments.overlap_assembly` implementation already enforces
three-dimensional non-collinear overlap and records per-step overlap RMSD.
Promotion adds the missing electronic-enrichment and attachment-rank gates; it
must never average CM5 or Mayer values across incompatible atom mappings.

## 3. CM5, Mayer and synthons

ORACLE selects one complete ZAFF0 population route.  The preferred route uses
paired L0 CM5/Mayer observables on the weighted-B preconformer, either for the
whole molecule or as a validated overlapping-fragment assembly.  The no-QM
route uses ORACLE electronegativity charges and Pauling bond orders for the
entire molecule.  Atomwise mixtures of the two routes are forbidden. SMITH has
already built one frozen SONIC definition at this point.
Mayer orders select soft members of SMITH's exocyclic `TORSION` family; LINK
relaxes only those SONICs with the ZAFF0 seed. If the geometry changes and a
whole-molecule calculation is allowed, ORACLE repeats paired L0 CM5/Mayer on
the resulting `R0`. The charge record contains:

- the raw CM5 charges (the stable library observable);
- the ARCHITECT-derived no-H-bond baseline used for this field build;
- the H-bond response and its charge-conserving transfer vector, if available;
- the final intrinsic charges used for this field build;
- Mayer total, plus explicitly labelled sigma, pi and pi-pi components.  The
  total is the QM/APOC observable; components derived by ORACLE from the total
  MUST be marked as derived and MUST NOT be described as independent QM
  observables;
- method, basis, executable, geometry hash and population provenance.

Only the intrinsic charge baseline from the selected complete route enters
synthon typing. H-bond and other
calibrated directional responses are retained as separate ZAFF electrostatic
terms and must never be counted a second time in the intrinsic charges. Each
channel exposes independent, charge-conserving polarization and charge-
transfer vectors through the common `matrix.chem.cm5_directional_response.v1`
contract.

The frozen synthon record is therefore a function of `(topology, R0, q_0,
B_0)`, where `(q_0,B_0)` is either `(CM5,Mayer)` or the complete
`(electronegativity,Pauling)` fallback. It includes `Zeff`, covalency, charge, sigma/pi indices, bond-order
components, ring membership and interaction classes.  Missing Mayer data falls
back to the already defined ORACLE estimate only when the manifest explicitly
marks the fallback; it is not mixed bond-by-bond with QM Mayer data.

The resulting synthon record and the selected intrinsic Gaussian charges are
sufficient inputs for automatic `ZAFF0` construction.  This
automatic construction MUST include bonded stretches/angles,
Morse-polynomial non-bonded/H-bond/X-bond terms, ring terms and the complete
primitive torsion set.  Torsion periodicities and seed coefficients are
generated from the same synthon descriptors (GFN-FF-analogous rules in ZAFF
functional forms); a field that lacks a generated torsion record MUST be
marked incomplete and rejected for ZAFF0 production use.

For scalable transfer, each enriched LCB26 entry SHOULD also publish a
versioned synthon-parameter table row keyed by atomic type and the descriptor
triple `(CM5, Zeff_norm, Mayer_central)`, where
`Zeff_norm=(Zeff-(Z-0.5))/5.5`.  The row contains the ZAFF0
parameter vectors, units, source level and uncertainty metadata.  A new
molecule selects compatible nearest rows and computes a normalized
Gaussian-distance weighted mean; multiple donors are retained in the
provenance and a one-donor result remains provisional.  This table is a
derived transfer view: it MUST be regenerated when underlying raw CM5/Mayer or
synthon records change and MUST never overwrite them.

### Coverage gaps and novel heavy-atom environments

When a molecular substructure (including a heavy atom or attachment
environment) is absent from both libraries, the resolver MUST use the
GFN-FF-like construction rules already defined for ZAFF, with ZAFF functional
forms and with the molecule's CM5 charges, Mayer bond orders and ORACLE synthon
descriptors as the controlling observables.  This is an explicit
`RULE_BASED_EXTRAPOLATION` stage, not an unlabelled library fallback.  Every
extrapolated term records its descriptor inputs, rule version, uncertainty and
the affected atom/primitive indices; it remains provisional until a matching
LCB entry or targeted QM calculation promotes it.

This rule covers the complete periodic table, Z=1--118. GAFF, MM3 and native
GFN-FF tables are preferred donor catalogues but never define elemental
coverage. Missing catalogue entries are resolved only by the common
`matrix_zaff.periodic_parameters` hierarchy described in ADR-0031. The same
compiled prior is consumed by every ZAFF client; private consumer-specific
element whitelists and fallback rules are forbidden. Periodically transferred
parameters must carry `PERIODIC_TRANSFER_REQUIRES_QM_REFINEMENT` provenance.

Existing implementation points: `matrix_oracle.electronic_population`,
`matrix_oracle.electrostatics`, `matrix_chem.hbond_charges`,
`matrix_chem.topology.atomic_synthons`, and `#SYNTHONS`.

## 4. Permanent ZAFF0--ZAFF3 hierarchy

KeyMaker exposes this scientific reference as
`architect-zaff-hierarchy.v6` with a pinned SHA-256 in the installed
`matrix_core` resource. ARCHITECT embeds its identifier and digest in the
compiled provider contract. An in-place change fails closed; a scientific
change requires a new protocol version and explicit user approval. This
reference specifies the hierarchy and does not itself certify an individual
fitted molecular field.

The A in ZAFF means **asymptotically correct at every level**, independently.
The previous level is evaluated and subtracted at every additional QM point;
ZAFF3 fits only the difference. A nonphysical ZAFF2 term cannot be canceled
only by ZAFF3. Bond stretches have a finite dissociation limit with vanishing
force; angle, out-of-plane and periodic torsional terms carry switches for
their defining bonds; cross terms vanish when a bond supporting their local
coordinates dissociates. All switches retain the fitted reference energy,
gradient and Hessian jet. Bare Cartesian quadratic tails and wrapped linear
dihedral displacements are inadmissible in a production ZAFF level. The
unchanged v1--v5 resources remain available as historical protocol records;
v6 is a separate version with an independently pinned hash.
The existing Cartesian `H0`--`H3` matrices are harmonic diagnostics, even when
their local eigenvalues are exact. Their bare quadratic evaluation has no
dissociation limit and cannot be presented as ZAFF0--ZAFF3. A molecular field
is promoted only after its native runtime, including nonbonded terms, passes
the per-level dissociation and periodicity checks.

The public hierarchy is versioned and nested. Before its information levels
are distinguished, ZAFF fixes one common analytic layer: continuous synthon
interpolation, Gaussian electrostatics, Exp-PE, coordinate-specific switches,
inverse-distance stretches, cosine angles and Fourier torsions. In particular,
the synthon-interpolated MM3 Morse stretch prior is translated once at ZAFF0
to `De[1-(r0/r)^p]^2`, with `p=alpha*r0`. The translation preserves `r0`,
`De`, and the Morse `k2`, while guaranteeing a non-negative, monotone,
short-range-repulsive continuation. ZAFF1--ZAFF3 update `r0` and `p` and add
asymptotically vanishing inverse-distance corrections and couplings. They do
not perform a later Morse-to-inverse-distance conversion. Historical Morse
artifacts remain readable for reproducibility but are not emitted by the v6
compiler.

For the preferred QM-derived
ZAFF0 path, the reference electronic population is obtained at
PBE0/def2-SVP on the declared reference geometry: the complete CM5 charge
vector, the complete Mayer bond-order record and their atom mapping are
stored together. ORACLE also provides a complete no-QM ZAFF0 route based on
electronegativity charges and Pauling bond orders. Both routes use identical
ZAFF functional forms and differ only in the electronic information supplied
to the synthons. The charge model, nonbonded parameters and topology are
then frozen across all four levels. In particular, Gaussian electrostatics
includes **all atom pairs**. Exp-PE is the sole van der Waals term: neither D3
nor D4 is added. In the certified ZAFF0--ZAFF3 hierarchy, covalent functions
and Exp-PE remain separate switchable components. The all-pair Exp-PE component and its derivatives are evaluated analytically
without discrete 1--2, 1--3, or 1--4 classes; it does not blend the covalent
Morse energy into Exp-PE. The covalent functions already describe bond dissociation. A complementary
noncovalent-to-covalent interpolation is reserved for a future model that
allows formation of new bonds and is not active in the certified hierarchy.

The phrase ``zero QM'' is reserved for the complete empirical fallback based
on electronegativity charges and Pauling bond orders.  A build that consumes
CM5 charges or Mayer orders is an electronically informed ZAFF0 build even if
no additional Hessian is supplied; the two routes are never mixed
atom-by-atom.

Gaussian charges recover the Coulomb asymptote for the declared charge state.
They do not, by themselves, describe charge relaxation when a polar bond is
broken.  A dissociation that changes fragment charge must therefore use an
explicit charge-response or coupled-state/EVB extension; a frozen-charge
ZAFF field is not promoted as a charge-transfer dissociation model.  Local
dissociation, bounded angles, periodic torsions and the Exp-PE nonbonded
limit remain enforced independently of that electronic charge-response
choice.


The levels are:

- `ZAFF0` is the library-generated starting field from either mapped CM5/Mayer
  observables or the complete ORACLE electronegativity/Pauling fallback and
  the corresponding ZAFF synthons. It translates MM3 atom-type Morse priors
  once into the permanent generalized inverse-power stretches,
  GAFF valence parameters, GAFF van der Waals parameters refitted to Exp-PE,
  and the established GFN-FF-analogous torsional rules. Continuous synthons
  interpolate between discrete donor types. It includes the complete electrostatic and
  applicable noncovalent terms. Its rigid exploration projection freezes
  covalent bond lengths and valence angles while leaving acyclic torsions
  and intermolecular rigid-body coordinates active; this projection remains
  the `ZAFF0` exploration interface.
- `ZAFF1` requires a reference geometry and a total or declared partial QM
  Hessian. Pareto selection balances accuracy, locality, sparsity and symmetry
  to obtain the smallest supported diagonal field, while every geminal X-H
  stretching pair retains its dissociating coupling. Unobserved directions of
  a partial Hessian retain their ZAFF0 priors. Stretches retain the permanent
  generalized inverse-power form, with `r0` fitted to cancel the electrostatic and
  van der Waals gradient at the declared stationarity geometry, `k2` from the
  corrected QM Hessian, and `De` fixed from the existing ZAFF library. The same stationarity requirement determines
  angle centers and torsional phases. These parameters generally differ from
  the corresponding geometric values. The stationarity geometry may differ
  from the geometry at which derivatives are acquired. The sole off-diagonal class is the
  dissociating coupling between geminal X-H stretches. The corrected QM
  Hessian determines its diagonal curvatures; couplings outside that class
  are deliberately left for ZAFF2, so ZAFF1 is not claimed to reproduce the
  complete QM Hessian. It nevertheless reproduces the declared reference
  geometry exactly as a stationary point of the complete bonded plus nonbonded
  field and supplies the first useful approximate harmonic model.
- `ZAFF2` uses the complete QM Hessian while retaining native ZAFF forms.
  Stretching coordinates are represented in inverse distance and constrained
  both by the QM quadratic jet and by the library `De` dissociation limit.
  Every required harmonic coupling is represented in switched ZAFF form after
  subtraction of analytic Gaussian electrostatics and van der
  Waals contributions. Gaussian electrostatics covers every pair. Covalent and
  Exp-PE functions remain separately switchable. ZAFF2 retains the same
  inverse-distance stretching continuation constrained by the library `De`,
  retains the other bounded diagonal forms, and adds every
  physical harmonic cross term required by the complete Hessian, including
  torsional couplings. Their switching functions preserve the native ZAFF
  asymptotes. Only couplings certified irrelevant to frequencies and mode
  subspaces are pruned. It therefore reproduces the complete QM harmonic field exactly
  at the reference while retaining dissociable bonds and periodic dihedrals
  globally. The torsional expression is a local harmonic representation:
  when a full-cycle scan becomes available, its periodic ZAFF form may be
  changed without changing the reference value, gradient or Hessian.
- `ZAFF3` is the complete anharmonic field in native ZAFF forms. It uses
  additional displaced data to fit diagonal and coupled terms and thereby
  reproduce the acquired local anharmonic field exactly through
  fourth order in native inverse-distance, cosine and Fourier variables.
  Periodic and other global scans determine the correctly continued LAM
  valleys beyond the local derivative region. At every displaced point the target is the QM energy, gradient
  and available Hessian **minus the complete ZAFF2 prediction**, including
  electrostatics and van der Waals terms. The added correction has zero value,
  gradient and Hessian at the harmonic reference, preserving the ZAFF2
  stationary point and quadratic field. The fitted ZAFF3 field contains the
  complete diagonal and off-diagonal anharmonic response supported by the
  acquired derivative order, and every term carries its native switching
  functions. Any later pruning is a separately certified compression of
  ZAFF3, not part of its definition.

For a physical rotor, all redundant torsional primitives belonging to its
axis form one block. ZAFF3 replaces the global continuation of that block
with a scan-fitted periodic Fourier representation. Its value, first and
second derivatives at the reference are constrained to the corresponding
ZAFF2 derivatives; the remaining coefficients use the scanned energies and
available gradients. Torsion--SAM couplings may acquire periodic switches
whose local second-order jet is unity, so their harmonic cross derivatives
are retained while the far-from-reference behavior can change. A simple
sine substitution alone is not an acceptance criterion: the total energy
and gradient must pass independent scan points and the reconstructed
Cartesian Hessian must still match the reference.

Writing the complete nonbonded field as V_nb and the fitted bonded fields as
V_b,n, the hierarchy is V_ZAFF,n = V_nb + V_b,n. The reference Cartesian
geometry x_ref is the stationary geometry assigned to ZAFF, even if it is not
the exact minimum of the QM method used for its derivatives. Let g_ref be the
QM gradient at x_ref, E_ref its QM energy and E_min the energy of the minimum
at that same QM level. The consistent stationary reference data are

    E_tilde(x) = E_QM(x) - (E_ref - E_min) - g_ref . (x - x_ref),
    g_tilde(x) = g_QM(x) - g_ref,
    H_tilde(x) = H_QM(x).

Thus E_tilde(x_ref) = E_min and g_tilde(x_ref) = 0, while an analytically
acquired Hessian is left untouched. The linear energy term is required when
the reference gradient is subtracted: otherwise the fitted energies and
gradients would describe different potentials. It also cancels identically
in finite differences of gradients. The offset E_ref - E_min is kept with the
QM provenance; if E_min is unavailable, an arbitrary reported energy zero
may be used but must not be described as the QM minimum energy.

At x_ref the bonded Cartesian target is H_b = H_QM - H_nb. The complete
stationary Hessian is projected onto the redundant primitive space with a
documented rank/gauge choice. ARCHITECT fits native terms against the
reconstructed **total Cartesian** derivatives, including analytic nonbonded
derivatives, so no separate B' correction is applied to the stationary QM
Hessian. Curvature of the native primitive functions is included automatically
when evaluating the model derivatives. The reconstructed Cartesian Hessian is
the certification invariant. At a ZAFF3 training point x_k the residual target
is Delta E_k = E_tilde(x_k) - V_ZAFF,2(x_k) - C, and the corresponding gradients
and available Hessians use the same subtraction. C aligns the common energy
zero and does not change derivatives.

H0--H2 remain compression diagnostics. H3 is the complete quadratic invariant
used by ZAFF2 and ZAFF3.

The native-variable fourth-order field is intentionally different from a QFF
in Cartesian normal modes. Inverse distances encode bond dissociation, cosine
variables are bounded and Fourier variables are periodic. The large diagonal
anharmonicity that is distributed over many normal-mode constants is therefore
local before coupling selection, so substantially fewer mixed couplings are
needed for the same energy, gradient and Hessian residual tolerances.

Ordinary hydrogen bonds are directional nonbonded terms with a C2 radial
switch and an angular envelope. ORACLE separately recognizes a transferable
acidic hydrogen when a nearby acceptor enters the covalent transfer range. The
hydrogen is then promoted to a redundant bicoordinated domain containing both
D-H and H-A distances and their difference. The corresponding ordinary
hydrogen-bond term is removed, so the interaction is never counted twice.

The resident directional evaluator and its construction-time batch evaluator
apply the same quintic C2 switch. The ORACLE contract removes contact evidence
for a promoted H--acceptor pair before compiling directional terms. Its zero
energy, gradient and Hessian at the outer cutoff are a separate invariant from
the promotion rule.

## 5. QM construction and zoom refinement

Given the reference geometry, its QM energy, gradient and analytic Cartesian
Hessian, and the matched QM minimum energy when an absolute energy anchor is
required, ARCHITECT:

1. applies the stationary QM energy/gradient convention above, subtracts the
   analytic Gaussian-electrostatic and van der Waals contributions, and fits
   bonded equilibrium parameters so that the **total** ZAFF gradient vanishes
   at x_ref. These parameters are model centers, not observed lengths or angles;
2. projects the stationary Hessian onto the redundant physical ZAFF catalog
   and checks the total reconstructed Cartesian Hessian;
3. builds ZAFF1 from fitted physical diagonal forms and geminal X-H couplings;
4. restores the complete quadratic residual field as ZAFF2;
5. acquires QM energies and Cartesian gradients at signed single-primitive
   displacements, then requests pair displacements in an order informed by the
   corrected harmonic couplings and unresolved validation residuals;
6. fits inverse-distance, cosine and Fourier ZAFF3 terms through fourth order
   to those point data, excluding four-distinct-primitive quartics by default;
7. separates small-amplitude modes (SAM) from large-amplitude modes (LAM).
   ORACLE supplies soft-dihedral evidence from the central-bond order; other
   candidates are promoted only when the corrected harmonic force field
   shows a low force constant. A torsional coordinate alone is a periodic
   candidate, not automatically a LAM. The scan gate groups coordinates by
   physical rotor axis.
   For SAM, it freezes the corrected complete quadratic field and the physical
   diagonal forms, then adds native local couplings in order of information
   gain. Every candidate support is rank checked; the smallest one passing
   independent energy, gradient and, where available, Hessian residual limits
   is retained. A failed gate requests a symmetry-distinct geometry that best
   resolves the unidentified term; neither a large normal-mode shift nor a
   fixed +/-2 delta stencil is by itself a point-selection rule;
8. scans every LAM before accepting ZAFF3. Symmetry-related torsional
   coordinates sharing one physical rotor use one scan. A periodic rotor is
   followed around its complete symmetry-unique cycle and fitted with a
   Fourier series whose order is increased only when interleaved holdout
   points demand it. Reflection symmetry may reduce the acquired points only
   after it has been verified. Inversion and proton-transfer coordinates use
   both sides and the turning region. If a relaxed scan switches conformer or
   electronic branch, ARCHITECT separates the wells and joins them through a
   consistent global surface rather than fitting one spurious Fourier series;
9. validates the SAM residuals, local LAM curvature and independent scan
   points before accepting each zoom round. All observables are evaluated
   with the Gaussian-electrostatic and van der Waals contribution restored.

The scan obligation applies to each distinct physical LAM, not to every
symmetry-equivalent or coordinate-redundant representation of the same rotor.
Hessian data at displaced geometries enter the SAM fit at those same points
when the electronic backend already provides them. The protocol never needs
to build a complete QM quartic field before selecting native ZAFF terms.
The existing diagonal-harmonic ARCHITECT action accepts an independent
stationarity geometry and verifies its total gradient there. The nonlinear
ZAFF compiler currently refits at its derivative geometry; it must not report
a different stationarity geometry as certified until both derivative conditions
have been checked at their respective points.

For glycine, the saved B3LYP-D3BJ/6-31G* data provide a useful partial
application of these gates. Its 24-coordinate analysis basis contains 17
non-torsional coordinates and seven torsional coordinates on three distinct
rotor axes. A saved 64-point scan covers the C--C rotor. For conformer I, the fitted physical PIC equilibrium centers cancel the total
Cartesian gradient of the separate covalent, electrostatic, and Exp-PE
components: the largest
component is 5.2e-11 hartree/bohr with frozen diagnostic PCS2 CM5/Mayer data.
The complete H3 harmonic representation recovers the reference eigenvalues,
but the current sparse physical PIC field has a 0.129 relative Cartesian
Hessian error. Its sparse-harmonic reconstruction RMS is 0.0449
hartree/angstrom squared, compared with 0.000991 for the untruncated PIC
reconstruction. A separate full-coupling refit of the evaluated native PIC
functions now preserves the 5.2e-11 hartree/bohr gradient and reduces the
physical Cartesian Hessian error from 0.129 to 7.5e-6 relative norm. This
uses 861 reference-centered couplings, so it is an exact local harmonic
reference, not yet a sparse transferable ZAFF2 field. Harmonic H3 agreement
alone is not a certified native ZAFF2 or ZAFF3 fit. The frozen PCS2 populations also come from a
different electronic level and geometry. For the saved scan,
an eighth-order Fourier fit to alternating scan points predicts the other
32 raw-QM energies with a maximum residual of 0.275 cm-1. The conformer-II
relaxed scan crosses a conformational branch: no Fourier order through 12
passes the same 0.35 cm-1 gate, with a best residual of 713 cm-1. The two
other rotor axes lack complete saved scans. Accordingly these data certify
neither a complete glycine ZAFF3 field nor its anharmonic frequencies; they
identify the required scans and the branch handling without inventing
additional SAM points. The read-only diagnostic is
`tools/benchmarks/architect_glycine_sam_lam.py`.

For glycine conformer I, the separate NH2 full-cycle acquisition and twelve
independent constrained midpoint optimizations are recorded in
`docs/reports/architect_glycine_zaff3_certification_audit_20261015.json`.
A Fourier representation of the raw relaxed QM energy reaches 0.46 cm-1
maximum error on those twelve new points. This is evidence that the physical
rotor profile is smooth, not certification of the complete field. Replacing
the ZAFF2 rotor block by a fitted Fourier term while keeping the nonrotor
bonded and nonbonded terms leaves 3.59 cm-1 maximum independent error;
simply replacing wrapped torsion displacements by sine leaves 6.38 cm-1.
The scan-fitted periodic coupling therefore remains a candidate, not the
default ZAFF form, until the total field passes the independent energy,
gradient and Hessian gates.

The initial complete PIC realization was not asymptotically acceptable:
wrapped torsional cross terms span about 77,936 cm-1 on the NH2 cycle. A
native switched realization using library Morse alpha values gives the same
reference energy and gradient and changes the Cartesian Hessian by at most
1.4e-8 hartree/angstrom squared in a numerical check; its bonded scan span
is about 10,147 cm-1. On this physical baseline, a correction fitted to the
QM-minus-complete-ZAFF2 residual still misses independent scan points by
6.32 cm-1. It therefore remains an unpromoted fit candidate. Its torsional
parameters and connected couplings must be refitted together before the
per-level asymptotic and independent-point gates can pass.

The H2O2 quartic-field coordinate check is recorded in
`docs/reports/architect_zaff_h2o2_hierarchy_20261014.json`. It subtracts the
frozen-CM5 Gaussian electrostatics and switched UFF-derived Exp-PE
energy before fitting the native local field, then adds the exact nonbonded
energy back at every validation point. The nonbonded quartic extraction has a
0.00024 cm-1 maximum error on a separate 128-point check. The complete local
quartic has a 0.00285 cm-1 maximum total-energy difference over 256 independent
mixed-mode points. A retrospective 15-term truncation of the already known
higher-order expansion reaches 0.0924 cm-1 on its 42 selection
points and 0.251 cm-1 on the independent points, meeting the agreed 0.35 cm-1
energy tolerance for this comparison. With the same ESALC-I kinetic field,
however, its GVPT2 fundamentals differ from those of the QM quartic by up to
57.18 cm-1. The complete ZAFF3 representation recovers the QM quartic
frequencies to numerical precision by construction. Consequently the 15-term
selection is an energy-screen result, not an accepted spectroscopic field;
the term mask must instead be selected from acquired internal-coordinate
points. In a dry run, the saved quartic field supplies synthetic energy and
gradient responses at 24 single-primitive points and four signed points for
each selected pair. With all 15 pairs, an orthogonal-pursuit fit retains 120
native higher-order terms. Its maximum energy difference on independent
points is 0.0023 cm-1, and its GVPT2 fundamentals differ from the saved
quartic by at most 1.89 cm-1. Including only the five or ten strongest pairs
gives 3.12 or 2.49 cm-1, respectively, in this diagnostic. The provisional
ZAFF field identifies the two O-H stretches and the torsion as the most
anharmonic modes for normal-mode refinement.
Six signed +/-2 delta energy/gradient points on these modes reduce the maximum
diagnostic frequency difference to 1.54 cm-1 with the same 120-term support.
The independent-point energy error remains 0.0023 cm-1. The full quartic
is a hidden point evaluator and comparison field, not the fit target or the
criterion for selecting terms. Its VPT2 frequencies are not presumed more
accurate than those of the internal-coordinate field. Production selection
must use independent QM energy and gradient residuals, with targeted Hessian,
asymptotic and spectroscopic checks after fitting. No new displaced QM jobs
were performed in this dry run.

The subsequent genuine H2O2 fit is recorded in
`docs/reports/architect_zaff_h2o2_real_fit_20261014.json`. It uses 84 new
single- and pair-primitive G16.C02 B3LYP/6-31G(d) energy-gradient points,
ten larger signed normal-mode points, and the analytic QM reference Hessian.
The local potential is fitted only to the 94 acquired energies and gradients;
the saved QM quartic is not a fit target. Sparse-support selection uses 145
independent cached energy-gradient points and rejects dense supports that
interpolate the local points but extrapolate poorly. The selected ten-term
ZAFF3 fit reproduces the complete reference harmonic Hessian to
1.1e-17 hartree per squared dimensionless coordinate. Its largest energy
residual is 0.635 cm-1 on the fitted larger displacements and 0.242 cm-1
on the independent cached points. Its six GVPT2 fundamentals are 278.97,
933.71, 1280.60, 1405.59, 3524.47 and 3526.57 cm-1. The saved QM quartic
differs by at most 20.13 cm-1 in the fundamentals, including 19.03 cm-1
for the torsion. This frequency difference is not the fit-selection target:
the periodic torsional surface is represented by a Fourier function, while a
quartic potential is only its local expansion. On the ten larger normal-mode
points, the saved QM quartic itself has an energy residual up to 14.45 cm-1.
The 120-term fit to the smaller displacement set is rejected because it gives
nonphysical frequencies and larger independent-point residuals.

For H2O2, a separate saved G16.C02 B3LYP/6-31G(d) rigid-torsion scan
validates an economical periodic acquisition. Reflection about 0 degrees
agrees to 1.3e-7 cm-1. An even Fourier series through harmonic five fitted
to 0, 60, 120, 180 degrees and the minimum (energies plus the four angular
gradients) differs from the other 20 saved scan energies by at most
2.43 cm-1 (1.22 cm-1 RMS) for the raw QM surface. After subtracting the
electrostatic and van der Waals energies and gradients, the saved analytic
torsional curvature at 120 degrees identifies a sixth cosine harmonic. The
resulting residual ZAFF Fourier fit differs from the 20 unused points by at
most 1.98 cm-1 (0.95 cm-1 RMS). The stored curvature is at 120 degrees, near
but not exactly at the reference minimum; a production fit uses the Hessian
at that minimum. No higher Fourier coefficients are inferred from these data.

The generalized inverse-power stretch retains the fixed library `De`; acquired
`k3` and `k4` are reproduced by asymptotically vanishing corrections in the
same inverse-distance variable.
When a ZAFF-library dissociation energy is imposed, the first otherwise free
higher coefficient enforces `sum(c_n)=De` without changing those derivatives.
Anharmonic data never alter the complete ZAFF2 quadratic invariant without an
explicit nested fit record.

Targeted QM jobs carry a frozen geometry mode (`L0_RIGID`, `L1_RIGID` or
`RELAXED`), an immutable geometry hash, QM level, displacement set, fitted term
mask and validation residuals. They may update only terms inside that mask.
LINK owns reference optimization and constrained displaced geometries, SMITH
owns the redundant catalog and independent analysis chart, ARCHITECT owns the
fit, and TRINITY owns normal modes and later vibrational derivatives.

The shared ARCHITECT native refinement fitter constructs a rank-certified
ordered support from weighted energy, gradient and, when available, Hessian
rows on the same acquired geometries. It evaluates native inverse-distance,
cosine-angle and sine-periodic monomials with analytic first and second
derivatives and selects candidates from the primitive topology without
requiring overall molecular symmetry. Native products require the defining
bond switches before they constitute an asymptotically correct ZAFF field.
Selection seeks the smallest tested support within the declared validation
thresholds. The complete harmonic Hessian and library Morse depths remain
fixed. Hessian rows
constrain the local third and fourth derivatives without adding arbitrary
displacement points; an energy-only holdout is insufficient for that purpose.

The H2O2 energy/gradient check selects ten native terms and has a maximum
independent energy residual of 0.242 cm-1. On H2CO, an energy/gradient-only fit
has small energy errors but differs from the saved QM quartic by about 31 cm-1
in its fundamentals. Incorporating the analytic QM Hessians already saved at
the same H2CO B3LYP/6-31G(d) points, and enforcing C2v symmetry, selects 57 of
67 symmetry-allowed native terms. The maximum fundamental difference falls to
0.58 cm-1, and the twelve larger single-mode points independently confirm
the energy surface within 0.0021 cm-1. They are not used in the fit or support
selection. The saved QM quartic is also an independent comparison, never a
fitting target.

## 6. Torsions and cyclic coordinates

Torsional periodicities and initial coefficients are assigned from synthons by
the GFN-FF analogue already used by the primitive force-field builder.  ZAFF2
may add derivative-informed corrections, but may not change the primitive
periodicity or ring basis.

For cycles, use the existing Fourier/ring-puckering representation when the
ring basis is closed and validated.  A new cyclic functional form is permitted
only when:

- it is periodic under the ring topology;
- its primitive gradient and Hessian are analytic or independently audited;
- it preserves the selected minimum-cycle basis and automorphism labels;
- it passes the same Cartesian E/G/H derivative tests as non-cyclic terms.

## 7. Primitive to SONIC transformation

After weighted-B preconformer assembly, SMITH constructs exactly one SONIC
definition from the ORACLE primitive contract. Preliminary Mayer orders then
select the soft members of SMITH's already classified exocyclic `TORSION`
family for LINK/ZAFF0-seed relaxation. The SONIC definition is not reconstructed
at `R0`: SMITH preserves its primitive/GIC identities and coefficients, updates
its reference geometry and primitive-B provenance, and evaluates its B matrix
at the new geometry. ARCHITECT does not refit in SONIC space. Instead:

- primitive parameters remain the source of truth;
- SONIC coefficients are transformed/projection views;
- the frozen SONIC identity hash is unchanged from preconformer to `R0`;
- the primitive and SONIC fields are compared at `R0` and on prescribed
  displacement probes;
- the serialized ZAFF artifact stores both coordinate contracts and their
  hashes.

## 8. Required artifact and acceptance gates

QM energies, gradients and Hessians must come from the same backend total-energy
convention. Gaussian SCF and formatted-checkpoint total energies already include
the requested D3BJ contribution: the separately printed dispersion energy must
not be added again. Preserve a separate checkpoint for every acquired point and
read its full-precision energy, geometry and derivatives through the existing
Gaussian reader. A scan reconstructed from rounded log values is diagnostic
evidence, not a certified derivative dataset.

When existing torsional parameters are refitted, constrain their combined
reference gradient and Hessian. Fit additional periodic torsion--SAM products
only after subtraction of the complete preceding field. Every product carries
switches for all its defining bonds. Products starting at third order and
Fourier combinations with zero first and second derivatives preserve the
reference harmonic field. Passing a one-dimensional scan energy threshold does
not certify the off-path gradients or the complete anharmonic field.

Every build writes a versioned manifest containing:

`protocol_schema`, input hashes, geometry source, `R0`/`theta0`, CM5/Mayer
provenance, synthon hash, level availability (`ZAFF0`, `ZAFF1`, `ZAFF2`,
`ZAFF3`), fitted/frozen parameter masks, primitive and SONIC contracts,
derivative diagnostics, validation partition, skipped stages and software
versions.

Acceptance requires:

1. topology/synthon hash unchanged between all levels;
2. charge conservation and no-H-bond CM5 separation;
3. finite, symmetric Hessians and documented rank regularization;
4. E/G/H agreement within level-specific tolerances;
5. primitive↔SONIC reconstruction and ring-periodicity checks;
6. reproducible serialization and cross-architecture tolerances.

The protocol is intentionally compatible with the current `matrix.zaff.force_field.v1`
artifact.  A future schema revision is required only when adding fields that
cannot be represented in the existing metadata/coordinate contracts.

## 9. ZAFF3 dynamics delivery

The default dynamics delivery is a continuation of the frozen spectroscopic
ZAFF3 field. Added periodic LAM--SAM products use the same inverse-distance,
cosine/Fourier variables and defining-bond switches as the parent field. A C2
outer window makes their energy, gradient and Hessian identically zero on the
spectroscopic stencil. This preserves the harmonic and anharmonic certificate
while allowing finite-amplitude E/G observations to determine the dynamics
domain. A single flexible-axis representative fixes the periodic phase, while
the other redundant dihedrals on that axis remain response coordinates; this
is required to obtain forces on every terminal atom of NH2, CH3 and analogous
rotors. Support compression is performed with refitting against the original
energy and force gates; it cannot use final frequencies as selection targets.

KeyMaker route `architect.fit_validate_zaff` with
`model=zaff3_dynamics` resolves to the immutable protocol
`zaff3-dynamics.v1`. Promotion requires independent off-grid QM points, a LINK
optimization certificate, a MIFUNE NVE energy-conservation certificate and a
serialized-field reload check. A field missing any of these records remains
pending and cannot be advertised as dynamics certified.
