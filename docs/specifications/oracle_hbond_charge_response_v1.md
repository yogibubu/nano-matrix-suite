# ORACLE local hydrogen-bond charge response protocol

Status: implementation and validation specification  
Schema: `matrix.zaff.hbond_charge_response.v1`
Runtime mode: `LOCAL_HBOND_CLOSED_FORM`  
General reference/fallback: `VARIATIONAL_QEQ_SQE`

## 1. Purpose

MATRIX provides two complementary electrostatic-response contracts.

1. `VARIATIONAL_QEQ_SQE` is the general polarizable model. It solves a
   constrained response problem, can include off-atom sites and CPCM, and is
   the reference whenever no validated local parametrization exists.
2. `LOCAL_HBOND_CLOSED_FORM` is a noniterative surrogate driven by ORACLE's
   continuous perception of hydrogen bonds. It is intended for the common
   regime in which most of the charge response is controlled by local
   donor--hydrogen--acceptor environments.

The local model is not a second electrostatic energy. It generates
geometry-dependent Gaussian charges and their analytic derivatives; ZAFF then
uses those charges in its unique topology-free electrostatic kernel. The
model applies without distinction to intermolecular, intramolecular,
solute--solvent, and solvent--solvent hydrogen bonds.

The water model is the closed-form adaptation of eqs 18--20 of Barone,
Carnimeo, Mancini, and Pagliai (ACS Omega 2022, DOI
`10.1021/acsomega.2c01110`). MATRIX replaces the integer contact counts by its
continuous hydrogen-bond strengths and uses CM5 charges for isolated water.
No new water fit is performed. The published TIP3P-FB condensed limit and
charge-transfer scale define the saturated endpoint and the signed
interfragment response. The runtime update remains local and noniterative.

## 2. Physical decomposition

For one continuously perceived contact \(D-H\cdots A\), the unit-strength
charge change is decomposed as

\[
\Delta\mathbf q =
\Delta\mathbf q_{\mathrm{pol}}^{D}
+\Delta\mathbf q_{\mathrm{pol}}^{A}
+Q_{\mathrm{CT}}(\mathbf e_D-\mathbf e_A).
\]

The donor and acceptor polarization terms separately conserve fragment
charge:

\[
\mathbf 1^\mathrm T\Delta\mathbf q_{\mathrm{pol}}^{D}=0,\qquad
\mathbf 1^\mathrm T\Delta\mathbf q_{\mathrm{pol}}^{A}=0.
\]

The last term is the explicit donor-to-acceptor charge-transfer channel. The
sign convention is that positive \(Q_{\mathrm{CT}}\) increases the donor
fragment charge and decreases the acceptor fragment charge. This convention
makes the decomposition unique: fitted fragment net charge is assigned to
the \(D\leftrightarrow A\) channel; the residual response inside each
fragment is polarization.

Polarization and charge transfer use the same smooth contact coordinate but
remain separately stored, fitted, switchable, and auditable. No fitted
charge vector may conceal which part changes a fragment charge.

### 2.1 Reference-CM5 fluctuation contract

CM5 charges are observations at a stored reference geometry, not necessarily
hydrogen-bond-free parameters. For response vectors \(\Delta\mathbf q_c\) and
reference strengths \(s_c^\mathrm{ref}\), state construction performs

\[
\mathbf q^0=\mathbf q^\mathrm{CM5}(\mathbf R_\mathrm{ref})
-\sum_c s_c^\mathrm{ref}\Delta\mathbf q_c.
\]

Runtime evaluation then uses

\[
\mathbf q(\mathbf R)=\mathbf q^0+\sum_c s_c(\mathbf R)\Delta\mathbf q_c
=\mathbf q^\mathrm{CM5}(\mathbf R_\mathrm{ref})
+\sum_c\left[s_c(\mathbf R)-s_c^\mathrm{ref}\right]\Delta\mathbf q_c.
\]

This is an exact algebraic round trip at the reference geometry and gives the
no-contact charge \(\mathbf q^0\) when all strengths vanish. The response may
therefore neither be subtracted twice during construction nor added to an
already environment-polarized CM5 vector without first performing the inverse
step. The serialized state stores the observation contract, reference
contacts, reference strengths, separated response components, and maximum
round-trip residual.

`auto` is the API default: supplied CM5 values are treated as
`environment_polarized`, whereas an electronegativity-derived fallback is
treated as `intrinsic`. `intrinsic` is also an explicit expert override for a
CM5 vector already stripped of every response represented by the selected
library.

The modeling hypothesis is deliberately local to charge *fluctuations*. The
reference CM5 vector contains the ordinary electronic response at its
reference structure. Additional polarization and charge transfer are assumed
to require a recognizable event. Hydrogen-bond formation is the first
production-calibrated event. Persistent changes in coordination, bond order,
ion pairing, metal coordination, or ring closure/opening are also detectable
from ORACLE topology and synthons, but must carry their own response schema
and parameters. Detection without calibration is an explicit out-of-domain
record, never permission to reuse a hydrogen-bond rule.

## 3. Continuous hydrogen-bond coordinate

The contact strength is

\[
s_{DHA}(\mathbf R)=A(R_{HA})B(\delta_{DHA})C(R_{HA}),
\qquad 0\le s_{DHA}\le 1,
\]

where \(\delta_{DHA}=\pi-\angle DHA\). The reference profile follows the
generalized-FQ work:

- \(R_0=1.85\) Å and \(\sigma_R=0.20\) Å;
- \(\delta_0=10^\circ\) and \(\sigma_\delta=10^\circ\);
- a unit plateau inside the reference distance/deviation;
- Gaussian decay outside the plateau.

MATRIX adds a quintic \(C^2\) radial taper between 2.60 and 3.00 Å. This makes
the pair-list support finite without truncating a nonzero force or Hessian.
The angular coordinate is evaluated from Cartesian vectors; no internal
coordinate transformation is performed at runtime.

ORACLE supplies the candidate contacts through its shared spatial
hydrogen-bond perception. Candidate selection must occur only where the
compact strength and its first two derivatives are already zero.

## 4. Water endpoint model

Water is the first resident parametrization.

- The zero-coordinate endpoint is the neutral isolated-water CM5 vector.
- The resident value is the symmetry-projected PBE0/def2-TZVP L0 result
  \((-0.674180563,+0.337090282,+0.337090282)e\); the unsymmetrized electronic
  observation remains in the validation archive.
- The fully coordinated endpoint is the published TIP3P-FB charge vector
  \((-0.84844,+0.42422,+0.42422)e\).
- The four capacities are the two donor hydrogens and two acceptor lone-pair
  capacities.
- The signed per-contact water--water charge transfer is the published
  \(\beta=0.10e\). It cancels exactly for a molecule that donates and accepts
  two contacts.

For the resident symmetric three-site representation, the hydrogen endpoint
shift is

\[
\Delta q_H=q_H^{\mathrm{condensed}}-q_H^{\mathrm{CM5}}.
\]

Half of this shift is assigned to the two donor capacities and half to the two
acceptor capacities, the symmetric specialization of the signed
missing-coordination correction of eq 18. The original \(\alpha=0.20\)
boundary parameter is thereby replaced by the stronger exact endpoint
condition appropriate to the CM5 baseline. A water that saturates both donor
hydrogens and both acceptor capacities reaches TIP3P-FB exactly; an isolated
water remains exactly CM5. Both endpoints are neutral. The central water of
the symmetric pentamer is therefore TIP3P-FB by construction, not by fitting
new pentamer data.

Alternative water models are installed by supplying a named condensed
endpoint and provenance. Changing the water model must not require changing
the evaluator.

## 5. Parametrization for general donor/acceptor synthons

Every library entry is keyed by a donor synthon, an acceptor synthon, their
electronic state, and the response schema. Two calibration routes are
supported.

### 5.1 Paired-CM5 route for non-water response classes

Perform coherent APOC/CM5 calculations with identical atom order, charge,
multiplicity, and electronic-structure level:

1. a reference state without the selected hydrogen bond;
2. a state containing one selected hydrogen bond.

The difference is divided by the strength of the reference contact to obtain
the unit-strength response. Fragment sums define \(Q_{\mathrm{CT}}\); after
removing that net transfer at \(D\) and \(A\), the remaining donor and
acceptor vectors are separately neutral polarization responses.

The comparison must not mix CM5 levels, geometries, fragments, or atom
orders. Changes outside the declared local response atoms above the locality
tolerance invalidate the local fit or require a larger synthon environment.

### 5.2 Variational teacher--student route

The preferred transferable parametrization uses the existing
`VARIATIONAL_QEQ_SQE` model as a teacher. Training geometries span:

- hydrogen-bond distance and angle;
- donor and acceptor coordination;
- representative synthon substitutions;
- isolated, noncovalent-complex, and solution environments;
- interior and boundary regions of finite boxes.

The student parameters are fitted under exact charge-conservation and
symmetry constraints. The objective may combine errors in charges, fragment
charge transfer, molecular dipoles, electrostatic/polarization energy,
forces, and Hessian actions. Energy and derivative data must come from the
same stationary teacher functional.

The paired-CM5 fit is not used to refit water--water response. For all other
donor/acceptor combinations it is the minimum dataset. The ensemble teacher
fit is the production route when enough observations exist. The final record
stores teacher model, training domain, boundary contract, fit residuals,
validation residuals, and provenance.

## 6. Multiple contacts, capacity, and symmetry

Contacts sharing one donor H or one acceptor capacity must be combined with a
permutation-invariant continuous saturation rule. The aggregate may not
exceed the declared donor or acceptor capacity. Equivalent atoms and lone
pairs share parameters according to the ORACLE synthon and symmetry state.

For water, donor capacity is one per hydrogen and acceptor capacity is two per
oxygen (or one per explicit lone-pair center). For other synthons the library
declares the capacities. No covalent 1--2/1--3/1--4 class is consulted by the
electrostatic energy.

The present implementation contains exact single-contact composition and
water missing-capacity restoration. A permutation-invariant overcoordination
saturator and its regression tests are required before a parametrization with
competing contacts is marked production-valid.

## 7. Mandatory finite-box boundary correction

A finite solvent box truncates hydrogen-bond coordination. Teacher and
student must use the same boundary correction; otherwise the student absorbs
a box-size artifact into local synthon parameters.

For a frozen spherical or ellipsoidal boundary, define the homothetic radius

\[
\rho(\mathbf r)=
\left\|\mathbf L^{-1}\mathbf U^\mathrm T(\mathbf r-\mathbf c)\right\|.
\]

A quintic \(C^2\) exposure function rises from zero at the declared onset
\(\rho_{\mathrm{on}}\) to one at \(\rho=1\). Boundary exposure fills only the
continuously missing donor and acceptor capacities. It does not add a net
fragment charge and does not invent a ghost charge-transfer partner.

The boundary record contains center, semiaxes, orientation, onset, response
schema, and whether the geometry is frozen. `NOT_APPLICABLE_ISOLATED_CLUSTER`
is allowed only for a genuine isolated cluster. A finite-box teacher
calculation with an unspecified or different boundary contract is invalid.

The ORACLE result exposes the boundary-only charge increment separately. A
variational teacher uses this increment to construct its boundary-corrected
reference state before solving QEq/SQE.

## 8. QM/MM electrostatic embedding

For ordinary electrostatically embedded QM/MM:

1. the electronic-structure program sees the current MM Gaussian charges and
   polarizes the QM density;
2. APOC obtains CM5 charges from that embedded QM density;
3. ORACLE uses the QM CM5 state and cross-boundary hydrogen bonds to update
   the MM polarization;
4. ZAFF evaluates MM--MM electrostatics; QM--MM electrostatics is counted once
   by the QM program.

QM--QM contacts are owned entirely by the QM calculation. For a contact that
crosses the QM/MM boundary, the local projection retains only the neutral
polarization response on the MM fragment and sets \(Q_{\mathrm{CT}}=0\).
This preserves the fixed QM electron number and total MM charge. MM--MM
contacts retain both polarization and charge transfer.

Explicit net charge transfer across the QM/MM boundary requires a different
charge-transfer embedding contract and is not silently enabled.

Previous-step MM charges provide a natural predictor. When fully mutual
consistency is required, the inexpensive local MM update is a macroiteration
around the QM SCF. Analytic forces and Hessians require the corresponding
stationary QM density response or the response data supplied by the QM
program; frozen CM5 values may not be treated as variationally stationary.

## 9. Analytic derivatives and ZAFF chain rule

For charges \(\mathbf q(\mathbf R)\) and electrostatic kernel
\(\mathbf K(\mathbf R)\),

\[
E_{\mathrm{el}}=
\frac12\mathbf q^\mathrm T\mathbf K\mathbf q.
\]

ORACLE returns:

- \(\mathbf q\);
- the sparse charge Jacobian \(\partial\mathbf q/\partial\mathbf R\);
- sparse charge Hessian entries
  \(\partial^2q_i/\partial R_\alpha\partial R_\beta\).

ZAFF evaluates the complete chain rule. In particular,

\[
\nabla E_{\mathrm{el}}=
\left.\nabla E_{\mathrm{el}}\right|_{\mathbf q}
+\left(\frac{\partial\mathbf q}{\partial\mathbf R}\right)^\mathrm T
\boldsymbol\phi,\qquad
\boldsymbol\phi=\mathbf K\mathbf q.
\]

The Hessian/Hessian-vector product contains fixed-charge kernel curvature,
charge-Jacobian response, potential response, and the charge-Hessian
contraction. No geometry-dependent charge is passed to a fixed-charge
gradient as though it were constant.

The Gaussian kernel uses the same FMM plus local penetration correction as
the rest of ZAFF. CPCM, when present, contributes to the potential and all
directional derivatives through the same response operator.

## 10. Execution levels and scaling

The public evaluator keeps three separate paths.

1. **Energy only.** Perceive local contacts, update charges, evaluate FMM plus
   pair-list electrostatics. No derivative buffers are allocated.
2. **Energy plus gradient.** Add sparse charge Jacobians and analytic
   potential contractions. This is the path for optimization, force-biased
   Monte Carlo, and molecular dynamics.
3. **Energy, gradient, and Hessian.** Add sparse second charge derivatives and
   analytic Hessian-vector products. A dense Hessian is materialized only for
   stationary-point characterization and frequencies.

Contact construction and local charge response scale with the hydrogen-bond
neighbor list. Long-range electrostatics uses FMM; Gaussian penetration and
other short-range terms use persistent pair lists. Candidate geometries,
walkers, and independent Hessian-vector columns can be evaluated in parallel
with deterministic reductions.

## 11. Selection, uncertainty, and fallback

The local model is selected only if all active donor--acceptor synthon pairs,
coordination states, and boundary conditions lie inside a validated library
domain. A record must provide:

- parameter and schema versions;
- endpoint/reference charge provenance;
- polarization and charge-transfer components;
- capacity and symmetry declarations;
- training and validation ranges;
- boundary contract;
- derivative and conservation audits;
- teacher/fallback identity.

Missing or out-of-domain rules fail closed to `VARIATIONAL_QEQ_SQE`. They do
not fall back to zero response or silently extrapolate. The variational model
is also the periodic audit reference for a long local-response trajectory.

## 12. Required validation

Before a local parametrization is production-valid:

- total charge is conserved to machine precision;
- each polarization component conserves its fragment charge;
- stored charge transfer equals the fitted fragment net change;
- isolated and saturated endpoints are reproduced;
- analytic charge Jacobians and Hessians match independent high-order checks;
- full electrostatic gradients and Hessian-vector products include the charge
  chain rule and match independent checks;
- symmetry-equivalent permutations give identical energies and covariant
  derivatives;
- boundary-interior and boundary-exposed training cases use the same teacher
  and student boundary contract;
- QM/MM projection preserves QM electron number and total MM charge;
- FMM/pair-list and direct references agree to declared tolerances;
- measured runtime demonstrates a useful speedup over variational QEq/SQE.

## 13. Current implementation map

- ORACLE implementation:
  `packages/matrix-oracle/src/matrix_oracle/hbond_charge_response.py`
- ZAFF analytic electrostatic chain rule:
  `packages/matrix-architect/src/matrix_architect/local_charge_electrostatics.py`
- General variational teacher:
  `packages/matrix-architect/src/matrix_architect/charge_response.py`
- Resident TIP3P-FB profile:
  `packages/matrix-architect/src/matrix_architect/tip3p_fb.py`
- Regression tests:
  `tests/test_matrix_oracle_hbond_charge_response.py`

The initial code provides continuous single-contact response, explicit
polarization/CT decomposition, paired-charge fitting, water CM5/condensed
endpoints, ellipsoidal boundary restoration, QM/MM projection, sparse first
and second charge derivatives, and the complete ZAFF electrostatic chain rule.
Ensemble teacher fitting, synthon-library persistence, and
permutation-invariant overcoordination saturation remain explicit completion
gates rather than undocumented assumptions.
